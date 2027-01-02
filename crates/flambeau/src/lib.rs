// SPDX-License-Identifier: Apache-2.0
//! Lexical and Tantivy query-compilation primitives for
//! [Flambeau](https://flambeau.dev).
//!
//! CI compares these primitives with the Python runtime on a shared corpus:
//! - NFKC, full case folding and dash normalization (`ＡＢ‑４８２１` -> `ab-4821`).
//! - Diacritic and European ligature folding (`folded_terms`), emitting
//!   an empty string for ASCII chunks.
//! - Identifier-preserving tokenization (`AB-4821`, `ORA-01555`, `v1.2.5`).
//! - Field-qualified Tantivy query compilation targeting Memgraph 3.12+
//!   `data.content` and `data.folded_terms` fields.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use caseless::Caseless;
use std::collections::{BTreeSet, HashSet};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

/// Result of compiling user text into a safe Memgraph Tantivy query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledQuery {
    /// Field-qualified Tantivy query string (`OR`-joined clauses).
    pub query: String,
    /// Ordered, deduplicated terms retained in the query.
    pub terms: Vec<String>,
    /// Alphanumeric identifier tokens (e.g., `ab-4821`, `ora-01555`).
    pub identifiers: BTreeSet<String>,
}

fn normalize_dash(ch: char) -> char {
    if matches!(
        ch,
        '\u{2010}' // hyphen
        | '\u{2011}' // non-breaking hyphen
        | '\u{2012}' // figure dash
        | '\u{2013}' // en dash
        | '\u{2014}' // em dash
        | '\u{2015}' // horizontal bar
        | '\u{2212}' // minus sign
        | '\u{FE58}' // small em dash
        | '\u{FE63}' // small hyphen-minus
        | '\u{FF0D}' // fullwidth hyphen-minus
    ) {
        '-'
    } else {
        ch
    }
}

fn is_word_char(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphanumeric();
    }
    // Python's [^\W_] accepts letters and numbers. Rust's is_alphabetic
    // additionally accepts combining marks in scripts such as Arabic.
    use GeneralCategory::*;
    matches!(
        get_general_category(ch),
        UppercaseLetter
            | LowercaseLetter
            | TitlecaseLetter
            | ModifierLetter
            | OtherLetter
            | DecimalNumber
            | LetterNumber
            | OtherNumber
    )
}

fn is_join_punct(ch: char) -> bool {
    matches!(ch, '.' | '/' | '_' | ':' | '@' | '+' | '#' | '-')
}

/// Apply NFKC, full Unicode case folding and dash normalization in that order.
///
/// Pure ASCII inputs follow a fast path with no Unicode dash scanning.
pub fn normalize(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    text.nfkc()
        .default_case_fold()
        .map(normalize_dash)
        .collect()
}

/// Expand the Python runtime's ligatures, then strip nonspacing marks after NFKD.
pub fn fold_token(token: &str) -> String {
    if token.is_ascii() {
        return token.to_string();
    }
    let mut expanded = String::with_capacity(token.len());
    for ch in token.chars() {
        match ch {
            'œ' => expanded.push_str("oe"),
            'æ' => expanded.push_str("ae"),
            'ß' => expanded.push_str("ss"),
            'ø' => expanded.push('o'),
            'ł' => expanded.push('l'),
            'đ' => expanded.push('d'),
            _ => expanded.push(ch),
        }
    }
    expanded
        .nfkd()
        .filter(|&ch| get_general_category(ch) != GeneralCategory::NonspacingMark)
        .collect()
}

/// Tokenize text while preserving repetitions, order, and identifier boundaries
/// (e.g., `AB‑4821` -> `ab-4821`, `ORA-01555` -> `ora-01555`).
pub fn tokenize(text: &str) -> Vec<String> {
    tokenize_normalized(normalize(text).chars())
}

fn tokenize_normalized(input: impl Iterator<Item = char>) -> Vec<String> {
    let chars: Vec<char> = input.collect();
    let n = chars.len();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < n {
        if !is_word_char(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && is_word_char(chars[i]) {
            i += 1;
        }
        // Extend across join punctuation only when followed by another word run.
        loop {
            let mut j = i;
            while j < n && is_join_punct(chars[j]) {
                j += 1;
            }
            if j > i && j < n && is_word_char(chars[j]) {
                i = j;
                while i < n && is_word_char(chars[i]) {
                    i += 1;
                }
            } else {
                break;
            }
        }
        let token: String = chars[start..i].iter().collect();
        tokens.push(token);
    }

    tokens
}

/// Return a sorted, space-separated list of folded forms for non-ASCII tokens.
///
/// ASCII content returns `""`. Some scripts remain non-ASCII after folding.
pub fn folded_terms(text: &str) -> String {
    if text.is_empty() || text.is_ascii() {
        return String::new();
    }
    // Tantivy lowercases indexed terms. Full query case folding would
    // lose the non-ASCII signal in Straße before we can index "strasse".
    let lower = text.nfkc().collect::<String>().to_lowercase();
    let mut folded = BTreeSet::new();
    for tok in tokenize_normalized(lower.chars().map(normalize_dash)) {
        if !tok.is_ascii() {
            let f = fold_token(&tok);
            if !f.is_empty() {
                folded.insert(f);
            }
        }
    }
    let mut out = String::new();
    for (idx, term) in folded.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(term);
    }
    out
}

fn is_identifier(token: &str) -> bool {
    token.chars().any(|c| c.is_ascii_digit()) && token.chars().any(|c| c.is_alphabetic())
}

fn is_safe_tantivy_letter(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || matches!(ch as u32, 0x00C0..=0x024F)
}

fn is_safe_tantivy_term(token: &str) -> bool {
    !token.is_empty()
        && token
            .chars()
            .all(|c| is_safe_tantivy_letter(c) || c == '_' || c == '-')
}

fn is_safe_tantivy_phrase(token: &str) -> bool {
    !token.is_empty()
        && token.chars().all(|c| {
            is_safe_tantivy_letter(c) || matches!(c, '.' | '_' | '/' | '@' | '+' | '#' | '-')
        })
}

/// Compile validated tokens into a Memgraph Tantivy query targeting
/// `data.content` and `data.folded_terms`.
pub fn compile_tantivy_query(query: &str, max_terms: usize) -> CompiledQuery {
    let mut seen = HashSet::new();
    let mut clauses = Vec::new();
    let mut terms = Vec::new();
    let mut identifiers = BTreeSet::new();

    for tok in tokenize(query) {
        if !seen.insert(tok.clone()) {
            continue;
        }
        if clauses.len() >= max_terms {
            break;
        }
        if is_identifier(&tok) {
            if tok.contains('/') || tok.contains(':') || !is_safe_tantivy_phrase(&tok) {
                continue;
            }
            let folded = fold_token(&tok);
            if folded != tok {
                clauses.push(format!(
                    "(data.content:\"{tok}\" OR data.folded_terms:\"{folded}\")"
                ));
            } else {
                clauses.push(format!("data.content:\"{tok}\""));
            }
            identifiers.insert(tok.clone());
            terms.push(tok);
            continue;
        }
        if !is_safe_tantivy_term(&tok) {
            continue;
        }
        if tok.chars().count() < 2 && !tok.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let folded = fold_token(&tok);
        if tok.contains('-') {
            clauses.push(format!(
                "(data.content:\"{tok}\" OR data.folded_terms:\"{folded}\")"
            ));
        } else {
            clauses.push(format!(
                "(data.content:{tok} OR data.folded_terms:{folded})"
            ));
        }
        terms.push(tok);
    }

    CompiledQuery {
        query: clauses.join(" OR "),
        terms,
        identifiers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_content_produces_empty_folded_terms() {
        assert_eq!(folded_terms(""), "");
        assert_eq!(folded_terms("Pure English document AB-4821"), "");
    }

    #[test]
    fn fullwidth_reference_is_recovered_before_tantivy_validation() {
        let compiled = compile_tantivy_query("ＡＢ-４８２１ AB‑4821", 24);
        assert_eq!(compiled.terms, ["ab-4821"]);
        assert_eq!(compiled.query, "data.content:\"ab-4821\"");
        assert!(compiled.identifiers.contains("ab-4821"));
        assert_eq!(folded_terms("ＡＢ-４８２１"), "");
        assert_eq!(compile_tantivy_query("ＡＢ-４８２１", 24), compiled);
    }

    #[test]
    fn casefold_query_but_lowercase_before_index_folding() {
        assert_eq!(normalize("Straße"), "strasse");
        assert_eq!(folded_terms("Straße"), "strasse");
        assert_eq!(folded_terms("STRASSE"), "");
        assert_eq!(tokenize("Straße STRASSE"), ["strasse", "strasse"]);
    }

    #[test]
    fn combining_marks_recompose_before_tokenization() {
        assert_eq!(tokenize("Cafe\u{301}"), ["café"]);
        assert_eq!(folded_terms("Cafe\u{301}"), "cafe");
        assert_eq!(
            compile_tantivy_query("Cafe\u{301}", 24),
            compile_tantivy_query("Café", 24)
        );
    }

    #[test]
    fn french_diacritics_and_european_ligatures_fold_compactly() {
        let got = folded_terms("Procédure d'évolution réseau, œuvre, Straße, Ægir, Łódź");
        assert_eq!(got, "aegir evolution lodz oeuvre procedure reseau strasse");
    }

    #[test]
    fn tokenize_preserves_reference_codes_and_normalizes_unicode_dashes() {
        let toks = tokenize("Ticket AB\u{2011}4821 and error ORA\u{2013}01555 (v1.2.5)!");
        assert_eq!(
            toks,
            vec!["ticket", "ab-4821", "and", "error", "ora-01555", "v1.2.5"]
        );
    }

    #[test]
    fn compile_tantivy_query_handles_identifiers_diacritics_and_metacharacters() {
        let compiled = compile_tantivy_query(
            "Procédure AB-4821 http/500 (bad:syntax) [inject]? révision",
            24,
        );
        assert!(compiled.identifiers.contains("ab-4821"));
        assert!(!compiled.identifiers.contains("http/500"));
        assert!(compiled.query.contains("data.content:\"ab-4821\""));
        assert!(compiled
            .query
            .contains("(data.content:procédure OR data.folded_terms:procedure)"));
        assert!(compiled
            .query
            .contains("(data.content:révision OR data.folded_terms:revision)"));
        assert!(!compiled.query.contains("bad:syntax"));
        assert!(!compiled.query.contains("http/500"));
    }

    #[test]
    fn compile_tantivy_query_respects_max_terms() {
        let compiled = compile_tantivy_query("alpha beta gamma delta", 2);
        assert_eq!(compiled.terms, vec!["alpha", "beta"]);
    }
}
