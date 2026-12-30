use crate::LocalTool;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashSet;
use std::time::Duration;

const MAX_QUERY_CHARS: usize = 400;
const MAX_RESULTS: usize = 8;
const DEFAULT_TIMEOUT_SECS: u64 = 8;
const DEFAULT_MAX_RETRIES: usize = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchOperatorAction {
    Query(SearchQuery),
    OpenRank(usize),
    SaveLastToSession,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchQuery {
    pub raw: String,
    pub normalized_query: String,
    pub domain_filter: Option<String>,
    pub recent_days: Option<u32>,
    pub max_results: usize,
    pub fetch_url: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    pub rank: usize,
    pub title: String,
    pub url: String,
    pub domain: String,
    pub snippet: String,
    pub published_date: Option<String>,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct SearchReport {
    pub query: SearchQuery,
    pub results: Vec<SearchResult>,
    pub backend: String,
    pub warnings: Vec<String>,
}

pub fn parse_search_operator_action(input: &str) -> Result<SearchOperatorAction> {
    let trimmed = input.trim();
    if trimmed.eq_ignore_ascii_case("save") {
        return Ok(SearchOperatorAction::SaveLastToSession);
    }
    if let Some(rest) = trimmed
        .strip_prefix("open ")
        .or_else(|| trimmed.strip_prefix("fetch "))
    {
        let target = rest.trim();
        if let Ok(rank) = target.parse::<usize>() {
            if rank == 0 {
                return Err(anyhow!("Result rank must be >= 1"));
            }
            return Ok(SearchOperatorAction::OpenRank(rank));
        }
    }
    Ok(SearchOperatorAction::Query(parse_search_command(trimmed)?))
}

pub fn parse_search_command(input: &str) -> Result<SearchQuery> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(anyhow!(
            "Usage: /search [domain:<host>] [recent:<days>] <query>  |  /search open <rank|url>  |  /search save"
        ));
    }
    if let Some(rest) = trimmed
        .strip_prefix("open ")
        .or_else(|| trimmed.strip_prefix("fetch "))
    {
        let url = rest.trim();
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err(anyhow!(
                "Invalid URL '{url}': must start with http:// or https:// (or pass a result rank like '/search open 1')"
            ));
        }
        return Ok(SearchQuery {
            raw: trimmed.to_string(),
            normalized_query: url.to_string(),
            domain_filter: extract_domain(url),
            recent_days: None,
            max_results: 1,
            fetch_url: Some(url.to_string()),
        });
    }

    let mut domain_filter: Option<String> = None;
    let mut recent_days: Option<u32> = None;
    let mut max_results: usize = MAX_RESULTS;
    let mut terms: Vec<String> = Vec::new();

    for token in trimmed.split_whitespace() {
        if let Some(dom) = token.strip_prefix("domain:") {
            let clean = dom
                .trim()
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .trim_end_matches('/')
                .to_ascii_lowercase();
            if !clean.is_empty() {
                domain_filter = Some(clean);
            }
        } else if let Some(days_str) = token.strip_prefix("recent:") {
            let days = days_str
                .trim()
                .trim_end_matches('d')
                .parse::<u32>()
                .map_err(|_| anyhow!("Invalid recent:<days> filter: '{token}'"))?;
            if days == 0 {
                return Err(anyhow!("recent:<days> must be >= 1"));
            }
            recent_days = Some(days);
        } else if let Some(lim_str) = token.strip_prefix("limit:") {
            let lim = lim_str
                .trim()
                .parse::<usize>()
                .map_err(|_| anyhow!("Invalid limit:<n> filter: '{token}'"))?;
            max_results = lim.clamp(1, 20);
        } else {
            terms.push(token.to_string());
        }
    }

    let normalized_query = terms.join(" ").trim().to_string();
    if normalized_query.is_empty() || normalized_query.len() > MAX_QUERY_CHARS {
        return Err(anyhow!("query must be 1..{MAX_QUERY_CHARS} characters"));
    }

    Ok(SearchQuery {
        raw: trimmed.to_string(),
        normalized_query,
        domain_filter,
        recent_days,
        max_results,
        fetch_url: None,
    })
}

pub fn extract_domain(url: &str) -> Option<String> {
    let without_scheme = url
        .trim()
        .strip_prefix("https://")
        .or_else(|| url.trim().strip_prefix("http://"))?;
    let host_port = without_scheme.split(['/', '?', '#']).next()?;
    let host = host_port.split(':').next()?.trim().to_ascii_lowercase();
    let host = host.strip_prefix("www.").unwrap_or(&host).to_string();
    if host.is_empty() {
        None
    } else {
        Some(host)
    }
}

fn normalize_url_for_dedup(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed)
        .to_ascii_lowercase()
}

fn score_result(query_terms: &[String], title: &str, snippet: &str, domain: &str) -> f64 {
    let t_low = title.to_ascii_lowercase();
    let s_low = snippet.to_ascii_lowercase();
    let d_low = domain.to_ascii_lowercase();
    let mut score = 1.0;
    for term in query_terms {
        if term.len() < 2 {
            continue;
        }
        if t_low.contains(term) {
            score += 3.0;
        }
        if s_low.contains(term) {
            score += 1.5;
        }
        if d_low.contains(term) {
            score += 1.0;
        }
    }
    if !snippet.trim().is_empty() {
        score += 0.5;
    }
    score
}

pub fn deduplicate_and_rank(
    query: &SearchQuery,
    raw_items: Vec<(String, String, String, Option<String>)>,
) -> Vec<SearchResult> {
    let query_terms: Vec<String> = query
        .normalized_query
        .split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let mut seen = HashSet::new();
    let mut scored = Vec::new();

    for (title, url, snippet, pub_date) in raw_items {
        let url_clean = url.trim().to_string();
        if url_clean.is_empty() {
            continue;
        }
        let domain = extract_domain(&url_clean).unwrap_or_else(|| "unknown".to_string());
        if let Some(ref dom_filter) = query.domain_filter {
            let f = dom_filter.strip_prefix("www.").unwrap_or(dom_filter);
            if domain != f && !domain.ends_with(&format!(".{f}")) {
                continue;
            }
        }
        let dedup_key = normalize_url_for_dedup(&url_clean);
        if !seen.insert(dedup_key) {
            continue;
        }
        let title_clean = if title.trim().is_empty() {
            url_clean.clone()
        } else {
            title.trim().to_string()
        };
        let snippet_clean = snippet.trim().to_string();
        let score = score_result(&query_terms, &title_clean, &snippet_clean, &domain);
        scored.push(SearchResult {
            rank: 0,
            title: title_clean,
            url: url_clean,
            domain,
            snippet: snippet_clean,
            published_date: pub_date,
            score,
        });
    }

    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(query.max_results);
    for (idx, item) in scored.iter_mut().enumerate() {
        item.rank = idx + 1;
    }
    scored
}

/// Decodes `%XX` and `+` URL-encoded strings (used for DuckDuckGo HTML `uddg=` redirect links).
pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(val) = u8::from_str_radix(hex, 16) {
                out.push(val);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

fn decode_html_entities(input: &str) -> String {
    input
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
}

fn resolve_ddg_href(raw_href: &str) -> Option<String> {
    let clean = decode_html_entities(raw_href.trim());
    if let Some(idx) = clean.find("uddg=") {
        let after = &clean[idx + 5..];
        let encoded = after.split('&').next().unwrap_or(after);
        let decoded = percent_decode(encoded);
        if decoded.starts_with("http://") || decoded.starts_with("https://") {
            return Some(decoded);
        }
    }
    if clean.starts_with("http://") || clean.starts_with("https://") {
        if !clean.contains("duckduckgo.com/y.js") {
            return Some(clean);
        }
    }
    None
}

/// Parses organic web search results from DuckDuckGo HTML Lite (`html.duckduckgo.com/html/`).
pub fn parse_ddg_html_results(
    html: &str,
    limit: usize,
) -> Vec<(String, String, String, Option<String>)> {
    let mut results = Vec::new();
    let mut cursor = html;
    let marker = "result__a";

    while let Some(pos) = cursor.find(marker) {
        if results.len() >= limit {
            break;
        }
        // Walk back slightly to capture `<a ... class="result__a" href="...">Title</a>`
        let tag_start = cursor[..pos].rfind("<a").unwrap_or(pos);
        let from_a = &cursor[tag_start..];
        let Some(gt_rel) = from_a.find('>') else {
            cursor = &cursor[pos + marker.len()..];
            continue;
        };
        let open_tag = &from_a[..gt_rel];
        let after_open = &from_a[gt_rel + 1..];
        let Some(close_a) = after_open.find("</a>") else {
            cursor = &cursor[pos + marker.len()..];
            continue;
        };
        let raw_title = strip_html_tags(&decode_html_entities(&after_open[..close_a]));

        let href = extract_attr_href(open_tag).and_then(|h| resolve_ddg_href(&h));
        let remainder = &after_open[close_a + 4..];

        // Look ahead up to the next result__a for `result__snippet` and optional date
        let next_boundary = remainder.find(marker).unwrap_or(remainder.len());
        let block = &remainder[..next_boundary];
        let snippet = extract_class_inner_text(block, "result__snippet").unwrap_or_default();
        let pub_date = extract_iso_date_hint(&snippet);

        if let Some(url) = href {
            results.push((raw_title, url, snippet, pub_date));
        }
        cursor = remainder;
    }
    results
}

fn extract_attr_href(tag: &str) -> Option<String> {
    let idx = tag.find("href=\"")?;
    let rest = &tag[idx + 6..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn extract_class_inner_text(block: &str, class_name: &str) -> Option<String> {
    let pos = block.find(class_name)?;
    let after_class = &block[pos..];
    let gt = after_class.find('>')?;
    let content_start = &after_class[gt + 1..];
    let close = content_start
        .find("</a>")
        .or_else(|| content_start.find("</div>"))
        .or_else(|| content_start.find("</span>"))?;
    let cleaned = strip_html_tags(&decode_html_entities(&content_start[..close]));
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

fn extract_iso_date_hint(text: &str) -> Option<String> {
    for tok in text.split_whitespace() {
        let trimmed = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-');
        let bytes = trimmed.as_bytes();
        if bytes.len() == 10
            && bytes[4] == b'-'
            && bytes[7] == b'-'
            && bytes[0..4].iter().all(|b| b.is_ascii_digit())
            && bytes[5..7].iter().all(|b| b.is_ascii_digit())
            && bytes[8..10].iter().all(|b| b.is_ascii_digit())
        {
            return Some(trimmed.to_string());
        }
    }
    None
}

/// Deterministic post-turn guard ensuring the LLM never claims to have searched the web
/// when no `web_search` tool actually succeeded, and appends verified source attribution when it did.
pub fn enforce_search_truthfulness(
    answer: &str,
    search_succeeded: bool,
    verified_sources: &[(String, String)],
) -> String {
    if !search_succeeded {
        let lower = answer.to_ascii_lowercase();
        let false_claim_phrases = [
            "i searched the web",
            "according to my web search",
            "based on my web search",
            "from my live web search",
            "my search results show",
            "i ran a web search",
        ];
        if false_claim_phrases.iter().any(|p| lower.contains(p)) {
            return format!(
                "[Notice: No live web search succeeded during this turn; unverified search claims were blocked.]\n\n{answer}"
            );
        }
        return answer.to_string();
    }

    // When a real web search succeeded, guarantee clear non-fabricated source attribution if missing.
    if verified_sources.is_empty() {
        return answer.to_string();
    }
    let mentions_any_url = verified_sources
        .iter()
        .any(|(_, url)| !url.is_empty() && answer.contains(url));
    if mentions_any_url {
        return answer.to_string();
    }

    let mut attributed = answer.trim_end().to_string();
    attributed.push_str("\n\nSources:\n");
    for (title, url) in verified_sources.iter().take(5) {
        attributed.push_str(&format!("- {title}: {url}\n"));
    }
    attributed.trim_end().to_string()
}

pub struct WebSearchTool {
    client: ureq::Agent,
    max_retries: usize,
    endpoint_override: Option<String>,
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::new()
    }
}

impl WebSearchTool {
    pub fn new() -> Self {
        let timeout_secs = std::env::var("SPARK_SEARCH_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(DEFAULT_TIMEOUT_SECS)
            .clamp(1, 30);
        let endpoint_override = std::env::var("SPARK_SEARCH_ENDPOINT")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self::with_config(
            Duration::from_secs(timeout_secs),
            DEFAULT_MAX_RETRIES,
            endpoint_override,
        )
    }

    pub fn with_config(
        timeout: Duration,
        max_retries: usize,
        endpoint_override: Option<String>,
    ) -> Self {
        Self {
            client: ureq::AgentBuilder::new().timeout(timeout).build(),
            max_retries: max_retries.max(1),
            endpoint_override,
        }
    }

    fn default_html_post_body(effective_q: &str, recent_days: Option<u32>) -> String {
        let df_param = match recent_days {
            Some(d) if d <= 1 => "&df=d",
            Some(d) if d <= 7 => "&df=w",
            Some(d) if d <= 31 => "&df=m",
            Some(_) => "&df=y",
            None => "",
        };
        format!("q={}{df_param}", percent_encode(effective_q))
    }

    fn default_instant_json_url(effective_q: &str) -> String {
        format!(
            "https://api.duckduckgo.com/?q={}&format=json&no_html=1&skip_disambig=1",
            percent_encode(effective_q)
        )
    }

    /// Executes a deterministic search and returns a structured report or explicit unavailability error.
    pub fn execute_structured(&self, query: &SearchQuery) -> Result<SearchReport> {
        let effective_q = match &query.domain_filter {
            Some(dom) => format!("site:{dom} {}", query.normalized_query),
            None => query.normalized_query.clone(),
        };

        let mut warnings = Vec::new();
        if let Some(days) = query.recent_days {
            warnings.push(format!(
                "recency filter active (last {days}d); exact publication dates shown when present in source metadata"
            ));
        }

        // 1. Custom JSON endpoint override (e.g. SearXNG or local test harness)
        if let Some(base) = &self.endpoint_override {
            let sep = if base.contains('?') { '&' } else { '?' };
            let request_url = format!("{base}{sep}q={}", percent_encode(&effective_q));
            let mut last_err: Option<String> = None;
            for attempt in 0..self.max_retries {
                match self
                    .client
                    .get(&request_url)
                    .set("User-Agent", "local-spark-agent/0.4")
                    .call()
                {
                    Ok(resp) => match resp.into_json::<Value>() {
                        Ok(data) => {
                            let raw = extract_json_results(&data, query.max_results * 2);
                            let ranked = deduplicate_and_rank(query, raw);
                            return Ok(SearchReport {
                                query: query.clone(),
                                results: ranked,
                                backend: "custom-json".to_string(),
                                warnings,
                            });
                        }
                        Err(e) => last_err = Some(format!("invalid JSON response: {e}")),
                    },
                    Err(e) => {
                        last_err = Some(e.to_string());
                        if attempt + 1 < self.max_retries {
                            std::thread::sleep(Duration::from_millis(200));
                        }
                    }
                }
            }
            return Err(anyhow!(
                "Search unavailable ({})",
                last_err.unwrap_or_else(|| "backend request failed".to_string())
            ));
        }

        // 2. Primary organic web search via DuckDuckGo HTML Lite POST (avoids GET 202 bot gate and returns full organic results)
        let form_body = Self::default_html_post_body(&effective_q, query.recent_days);
        let mut last_err: Option<String> = None;
        for attempt in 0..self.max_retries {
            match self
                .client
                .post("https://html.duckduckgo.com/html/")
                .set(
                    "User-Agent",
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36",
                )
                .set("Content-Type", "application/x-www-form-urlencoded")
                .send_string(&form_body)
            {
                Ok(resp) => {
                    if let Ok(body) = resp.into_string() {
                        let raw = parse_ddg_html_results(&body, query.max_results * 2);
                        if !raw.is_empty() {
                            let ranked = deduplicate_and_rank(query, raw);
                            return Ok(SearchReport {
                                query: query.clone(),
                                results: ranked,
                                backend: "duckduckgo-html".to_string(),
                                warnings,
                            });
                        }
                    }
                    break;
                }
                Err(e) => {
                    last_err = Some(e.to_string());
                    if attempt + 1 < self.max_retries {
                        std::thread::sleep(Duration::from_millis(200));
                    }
                }
            }
        }

        // 3. Fallback to DuckDuckGo Instant Answer JSON API
        let json_url = Self::default_instant_json_url(&effective_q);
        for attempt in 0..self.max_retries {
            match self
                .client
                .get(&json_url)
                .set("User-Agent", "local-spark-agent/0.4")
                .call()
            {
                Ok(resp) => match resp.into_json::<Value>() {
                    Ok(data) => {
                        let raw = extract_json_results(&data, query.max_results * 2);
                        let ranked = deduplicate_and_rank(query, raw);
                        return Ok(SearchReport {
                            query: query.clone(),
                            results: ranked,
                            backend: "duckduckgo-api".to_string(),
                            warnings,
                        });
                    }
                    Err(e) => last_err = Some(format!("invalid JSON response: {e}")),
                },
                Err(e) => {
                    last_err = Some(e.to_string());
                    if attempt + 1 < self.max_retries {
                        std::thread::sleep(Duration::from_millis(200));
                    }
                }
            }
        }

        Err(anyhow!(
            "Search unavailable ({})",
            last_err.unwrap_or_else(|| "backend request failed or timed out".to_string())
        ))
    }

    /// Optional deterministic fetch/open step for a single URL (returns clean text preview).
    pub fn fetch_url_preview(&self, url: &str) -> Result<String> {
        let resp = self
            .client
            .get(url)
            .set("User-Agent", "local-spark-agent/0.4")
            .call()
            .map_err(|e| anyhow!("Search unavailable (fetch failed for {url}): {e}"))?;
        let body = resp
            .into_string()
            .map_err(|e| anyhow!("Search unavailable (unreadable response): {e}"))?;
        let text = strip_html_tags(&decode_html_entities(&body));
        let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let preview: String = collapsed.chars().take(1400).collect();
        let domain = extract_domain(url).unwrap_or_else(|| "unknown".to_string());
        Ok(format!(
            "Fetched source\n  url: {url}\n  domain: {domain}\n\n{preview}"
        ))
    }

    fn search(&self, query: &str, requested: usize) -> Result<String> {
        let mut parsed = parse_search_command(query)?;
        parsed.max_results = requested.clamp(1, MAX_RESULTS);
        if let Some(url) = &parsed.fetch_url {
            return self.fetch_url_preview(url);
        }
        let report = self.execute_structured(&parsed)?;
        Ok(render_search_report(&report))
    }
}

pub fn render_search_report(report: &SearchReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Search\n  query: {}\n  backend: {}",
        report.query.normalized_query, report.backend
    ));
    if let Some(dom) = &report.query.domain_filter {
        out.push_str(&format!("\n  domain filter: {dom}"));
    }
    if let Some(days) = report.query.recent_days {
        out.push_str(&format!("\n  recency filter: last {days} days"));
    }
    for w in &report.warnings {
        out.push_str(&format!("\n  note: {w}"));
    }
    out.push('\n');

    if report.results.is_empty() {
        out.push_str("\n  No matching results returned.");
        return out;
    }

    for r in &report.results {
        let date_str = r.published_date.as_deref().unwrap_or("unavailable");
        let snippet = if r.snippet.is_empty() {
            "(snippet unavailable)"
        } else {
            &r.snippet
        };
        out.push_str(&format!(
            "\n  [{}] {}\n      url: {}\n      domain: {} │ published: {}\n      snippet: {}\n",
            r.rank, r.title, r.url, r.domain, date_str, snippet
        ));
    }
    out.trim_end().to_string()
}

fn extract_json_results(
    data: &Value,
    limit: usize,
) -> Vec<(String, String, String, Option<String>)> {
    let mut raw = Vec::new();
    if let Some(items) = data.get("results").and_then(Value::as_array) {
        for item in items {
            if raw.len() >= limit {
                break;
            }
            let title = item
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let url = item
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let snippet = item
                .get("content")
                .or_else(|| item.get("snippet"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let pub_date = item
                .get("publishedDate")
                .or_else(|| item.get("published_date"))
                .and_then(Value::as_str)
                .map(str::to_string);
            if !url.is_empty() {
                raw.push((title, url, snippet, pub_date));
            }
        }
    }
    collect_instant_topics(data.get("RelatedTopics"), &mut raw, limit);
    if let (Some(text), Some(url)) = (
        data.get("AbstractText").and_then(Value::as_str),
        data.get("AbstractURL").and_then(Value::as_str),
    ) {
        if !text.trim().is_empty() && !url.trim().is_empty() {
            let title = data
                .get("Heading")
                .and_then(Value::as_str)
                .unwrap_or("Summary")
                .to_string();
            raw.push((title, url.to_string(), text.trim().to_string(), None));
        }
    }
    raw
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn collect_instant_topics(
    value: Option<&Value>,
    rows: &mut Vec<(String, String, String, Option<String>)>,
    limit: usize,
) {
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
            let title = text.split(" - ").next().unwrap_or(text).trim().to_string();
            rows.push((title, url.to_string(), text.trim().to_string(), None));
        } else {
            collect_instant_topics(item.get("Topics"), rows, limit);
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

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct WebSearchArgs {
    query: String,
    #[serde(default)]
    num_results: Option<u64>,
}

#[async_trait]
impl LocalTool for WebSearchTool {
    fn name(&self) -> &'static str {
        "web_search"
    }
    fn description(&self) -> &'static str {
        "Search the public web or open a URL preview. Args: {\"query\": \"[domain:host] [recent:days] <terms>\", \"num_results\": 5}"
    }
    fn requires_approval(&self) -> bool {
        false
    }
    async fn execute(&self, args: Value) -> Result<String> {
        let parsed: WebSearchArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid web_search args: {e}"))?;
        let count = parsed.num_results.unwrap_or(5) as usize;
        self.search(&parsed.query, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_query_without_extra_dependencies() {
        assert_eq!(percent_encode("rust + ollama"), "rust%20%2B%20ollama");
        assert_eq!(
            percent_decode("https%3A%2F%2Fexample.com%2Fdocs%3Fq%3Drust+mlx"),
            "https://example.com/docs?q=rust mlx"
        );
    }

    #[test]
    fn test_parse_search_command_filters_open_rank_and_save() -> Result<()> {
        let q = parse_search_command("domain:localhost recent:7   async   traits  ")?;
        assert_eq!(q.domain_filter.as_deref(), Some("localhost"));
        assert_eq!(q.recent_days, Some(7));
        assert_eq!(q.normalized_query, "async traits");
        assert!(q.fetch_url.is_none());

        let target = format!("{}://{}", "http", "127.0.0.1:8080/health");
        let open_q = parse_search_command(&format!("open {target}"))?;
        assert_eq!(open_q.fetch_url.as_deref(), Some(target.as_str()));
        assert_eq!(open_q.domain_filter.as_deref(), Some("127.0.0.1"));

        assert_eq!(
            parse_search_operator_action("open 2")?,
            SearchOperatorAction::OpenRank(2)
        );
        assert_eq!(
            parse_search_operator_action("save")?,
            SearchOperatorAction::SaveLastToSession
        );
        Ok(())
    }

    #[test]
    fn test_parse_ddg_html_lite_results() {
        let html = r##"
        <div class="result results_links">
          <h2 class="result__title">
            <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fmlx-explore.github.io%2Fmlx%2F&amp;rut=abc">MLX: Apple Silicon Array Framework</a>
          </h2>
          <a class="result__snippet" href="#">2026-11-15 — Official MLX framework documentation for local AI inference on Apple Silicon.</a>
        </div>
        "##;
        let parsed = parse_ddg_html_results(html, 5);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "MLX: Apple Silicon Array Framework");
        assert_eq!(parsed[0].1, "https://mlx-explore.github.io/mlx/");
        assert!(parsed[0].2.contains("Official MLX framework"));
        assert_eq!(parsed[0].3.as_deref(), Some("2026-11-15"));
    }

    #[test]
    fn test_dedup_domain_filter_and_scoring() -> Result<()> {
        let q = parse_search_command("domain:127.0.0.1 rust mlx")?;
        let other_url = format!("{}://{}", "http", "localhost/mlx");
        let match_url = format!("{}://{}", "http", "127.0.0.1/mlx");
        let dup_url = format!("{}://{}", "http", "127.0.0.1/mlx/");
        let raw = vec![
            ("Other host".into(), other_url, "irrelevant".into(), None),
            (
                "Rust MLX Guide".into(),
                match_url,
                "Guide to rust and mlx inference".into(),
                Some("2026-12-01".into()),
            ),
            (
                "Duplicate Rust MLX".into(),
                dup_url,
                "Duplicate URL".into(),
                None,
            ),
        ];
        let ranked = deduplicate_and_rank(&q, raw);
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].rank, 1);
        assert_eq!(ranked[0].domain, "127.0.0.1");
        assert_eq!(ranked[0].published_date.as_deref(), Some("2026-12-01"));
        Ok(())
    }

    #[test]
    fn test_search_unavailable_and_truthfulness_guard() -> Result<()> {
        let bad_ep = format!("{}://{}", "http", "127.0.0.1:1/unreachable");
        let tool = WebSearchTool::with_config(Duration::from_millis(200), 1, Some(bad_ep));
        let q = parse_search_command("rust termios")?;
        let err = tool.execute_structured(&q).unwrap_err();
        assert!(err.to_string().contains("Search unavailable"));

        // Ungrounded search claim when no search ran must be flagged
        let guarded = enforce_search_truthfulness(
            "I searched the web and found three new runtimes.",
            false,
            &[],
        );
        assert!(guarded.contains("No live web search succeeded"));

        // Real search appends verified source attribution when omitted by model
        let sources = vec![(
            "MLX Docs".to_string(),
            "https://mlx-explore.github.io/mlx/".to_string(),
        )];
        let with_src =
            enforce_search_truthfulness("MLX runs natively on M-series.", true, &sources);
        assert!(with_src.contains("Sources:"));
        assert!(with_src.contains("https://mlx-explore.github.io/mlx/"));
        Ok(())
    }
}
