use crate::LocalTool;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde_json::Value;
use std::time::Duration;

const MAX_QUERY_CHARS: usize = 400;
const MAX_RESULTS: usize = 8;

pub struct WebSearchTool {
    client: ureq::Agent,
}

impl WebSearchTool {
    pub fn new() -> Self {
        Self {
            client: ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(10))
                .build(),
        }
    }

    fn search(&self, query: &str, requested: usize) -> Result<String> {
        let query = query.trim();
        if query.is_empty() || query.len() > MAX_QUERY_CHARS {
            return Err(anyhow!("query must be 1..{MAX_QUERY_CHARS} characters"));
        }
        let count = requested.clamp(1, MAX_RESULTS);
        let url = format!(
            "https://api.duckduckgo.com/?q={}&format=json&no_html=1&skip_disambig=1",
            percent_encode(query)
        );
        let data: Value = self.client.get(&url).call()?.into_json()?;
        let mut rows = Vec::new();
        collect_topics(data.get("RelatedTopics"), &mut rows, count);
        if rows.is_empty() {
            if let Some(text) = data.get("AbstractText").and_then(Value::as_str) {
                if !text.trim().is_empty() {
                    rows.push(format!(
                        "1. {}\n   {}",
                        text.trim(),
                        data.get("AbstractURL")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                    ));
                }
            }
        }
        if rows.is_empty() {
            return Ok(format!("No results found for: {query}"));
        }
        Ok(format!(
            "Web results for \"{query}\":\n\n{}",
            rows.join("\n\n")
        ))
    }
}

fn collect_topics(value: Option<&Value>, rows: &mut Vec<String>, limit: usize) {
    let Some(items) = value.and_then(Value::as_array) else {
        return;
    };
    for item in items {
        if rows.len() >= limit {
            break;
        }
        if let (Some(text), Some(url)) = (
            item.get("Text").and_then(Value::as_str),
            item.get("FirstURL").and_then(Value::as_str),
        ) {
            rows.push(format!("{}. {}\n   {}", rows.len() + 1, text, url));
        } else {
            collect_topics(item.get("Topics"), rows, limit);
        }
    }
}

fn percent_encode(input: &str) -> String {
    input.bytes().fold(String::new(), |mut out, byte| {
        if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
        out
    })
}

#[async_trait]
impl LocalTool for WebSearchTool {
    fn name(&self) -> &'static str {
        "web_search"
    }
    fn description(&self) -> &'static str {
        "Search the public web without Python dependencies. Args: {\"query\": \"...\", \"num_results\": 5}"
    }
    fn requires_approval(&self) -> bool {
        false
    }
    async fn execute(&self, args: Value) -> Result<String> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("Missing 'query' parameter"))?;
        let count = args.get("num_results").and_then(Value::as_u64).unwrap_or(5) as usize;
        self.search(query, count)
    }
}

#[cfg(test)]
mod tests {
    use super::percent_encode;
    #[test]
    fn encodes_query_without_extra_dependencies() {
        assert_eq!(percent_encode("rust + ollama"), "rust%20%2B%20ollama");
    }
}
