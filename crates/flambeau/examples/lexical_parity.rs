// SPDX-License-Identifier: Apache-2.0
//! Batch driver for scripts/check_rust_parity.py. Input is a JSON array
//! of [text, max_terms] pairs. Output is one JSON result per line.
use flambeau::{compile_tantivy_query, fold_token, folded_terms, normalize, tokenize};
use serde_json::json;
use std::io;

fn main() -> serde_json::Result<()> {
    let cases: Vec<(String, usize)> = serde_json::from_reader(io::stdin().lock())?;
    for (text, limit) in cases {
        let compiled = compile_tantivy_query(&text, limit);
        let tokens = tokenize(&text);
        let result = json!({
            "normalize": normalize(&text),
            "tokenize": tokens,
            "fold_token": tokens.iter().map(|t| fold_token(t)).collect::<Vec<_>>(),
            "folded_terms": folded_terms(&text),
            "query": compiled.query,
            "terms": compiled.terms,
            "identifiers": compiled.identifiers,
        });
        println!("{result}");
    }
    Ok(())
}
