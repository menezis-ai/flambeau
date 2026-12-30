// SPDX-License-Identifier: Apache-2.0
//! Zero-dependency lexical and Tantivy query-compilation primitives for
//! [Flambeau](https://flambeau.dev).
//!
//! These primitives match the reference Python runtime behavior:
//! - Unicode dash normalization (`AB‑4821` -> `ab-4821`).
//! - Compact ASCII diacritic and European ligature folding (`folded_terms`),
//!   emitting an empty string for pure ASCII/English chunks (zero RAM overhead).
//! - Identifier-preserving tokenization (`AB-4821`, `ORA-01555`, `v1.2.5`).
//! - Injection-proof Tantivy query compilation targeting Memgraph 3.12+
//!   `data.content` and `data.folded_terms` fields.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeSet, HashSet};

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

fn is_unicode_dash(ch: char) -> bool {
    matches!(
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
    )
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() && ch != '_'
}

fn is_join_punct(ch: char) -> bool {
    matches!(ch, '.' | '/' | '_' | ':' | '@' | '+' | '#' | '-')
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F
    )
}

/// Normalize dashes and letter case consistently across chunks and queries.
///
/// Pure ASCII inputs follow a fast path with no Unicode dash scanning.
pub fn normalize(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_unicode_dash(ch) {
            out.push('-');
        } else {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
        }
    }
    out
}

fn fold_latin_char(ch: char) -> Option<&'static str> {
    match ch {
        'œ' => Some("oe"),
        'æ' => Some("ae"),
        'ß' => Some("ss"),
        'ø' => Some("o"),
        'ł' => Some("l"),
        'đ' => Some("d"),
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => Some("a"),
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => Some("c"),
        'ď' => Some("d"),
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => Some("e"),
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => Some("g"),
        'ĥ' | 'ħ' => Some("h"),
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => Some("i"),
        'ĵ' => Some("j"),
        'ķ' => Some("k"),
        'ĺ' | 'ļ' | 'ľ' | 'ŀ' => Some("l"),
        'ñ' | 'ń' | 'ņ' | 'ň' | 'ŉ' => Some("n"),
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ŏ' | 'ő' => Some("o"),
        'ŕ' | 'ŗ' | 'ř' => Some("r"),
        'ś' | 'ŝ' | 'ş' | 'š' | 'ſ' => Some("s"),
        'ţ' | 'ť' | 'ŧ' => Some("t"),
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => Some("u"),
        'ŵ' => Some("w"),
        'ý' | 'ÿ' | 'ŷ' => Some("y"),
        'ź' | 'ż' | 'ž' => Some("z"),
        _ => None,
    }
}

/// ASCII-fold a normalized token (European ligatures and Latin diacritics).
pub fn fold_token(token: &str) -> String {
    if token.is_ascii() {
        return token.to_string();
    }
    let mut out = String::with_capacity(token.len());
    for ch in token.chars() {
        if is_combining_mark(ch) {
            continue;
        }
        if let Some(mapped) = fold_latin_char(ch) {
            out.push_str(mapped);
        } else {
            out.push(ch);
        }
    }
    out
}

/// Tokenize text while preserving repetitions, order, and identifier boundaries
/// (e.g., `AB‑4821` -> `ab-4821`, `ORA-01555` -> `ora-01555`).
pub fn tokenize(text: &str) -> Vec<String> {
    let normalized = normalize(text);
    let chars: Vec<char> = normalized.chars().collect();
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

/// Return a compact, sorted, space-separated string of ASCII-folded forms for
/// accented or ligature tokens only.
///
/// Pure ASCII/English content returns `""` (zero RAM overhead on chunk nodes).
pub fn folded_terms(text: &str) -> String {
    if text.is_empty() || text.is_ascii() {
        return String::new();
    }
    let mut folded = BTreeSet::new();
    for tok in tokenize(text) {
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
            is_safe_tantivy_letter(c)
                || matches!(c, '.' | '_' | '/' | '@' | '+' | '#' | '-')
        })
}

/// Compile arbitrary user text into a safe, injection-proof Memgraph Tantivy
/// query targeting `data.content` and `data.folded_terms`.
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
    fn french_diacritics_and_european_ligatures_fold_compactly() {
        let got = folded_terms("Procédure d'évolution réseau, œuvre, Straße, Ægir, Łódź");
        assert_eq!(got, "aegir evolution lodz oeuvre procedure reseau strasse");
    }

    #[test]
    fn tokenize_preserves_reference_codes_and_normalizes_unicode_dashes() {
        let toks = tokenize("Ticket AB\u{2011}4821 and error ORA\u{2013}01555 (v1.2.5)!");
        assert_eq!(toks, vec!["ticket", "ab-4821", "and", "error", "ora-01555", "v1.2.5"]);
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
        assert!(
            compiled
                .query
                .contains("(data.content:procédure OR data.folded_terms:procedure)")
        );
        assert!(
            compiled
                .query
                .contains("(data.content:révision OR data.folded_terms:revision)")
        );
        assert!(!compiled.query.contains("bad:syntax"));
        assert!(!compiled.query.contains("http/500"));
    }

    #[test]
    fn compile_tantivy_query_respects_max_terms() {
        let compiled = compile_tantivy_query("alpha beta gamma delta", 2);
        assert_eq!(compiled.terms, vec!["alpha", "beta"]);
    }
}
