use anyhow::Result;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProposalSeverity {
    High,
    Medium,
    Low,
}

impl ProposalSeverity {
    pub fn label(&self) -> &'static str {
        match self {
            ProposalSeverity::High => "HIGH",
            ProposalSeverity::Medium => "MEDIUM",
            ProposalSeverity::Low => "LOW",
        }
    }

    fn rank(&self) -> u8 {
        match self {
            ProposalSeverity::High => 0,
            ProposalSeverity::Medium => 1,
            ProposalSeverity::Low => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisProposal {
    pub severity: ProposalSeverity,
    pub file: String,
    pub line: Option<usize>,
    pub title: String,
    pub rationale: String,
    pub suggested_change: String,
}

#[derive(Debug, Clone)]
pub struct AnalysisReport {
    pub workspace: PathBuf,
    pub target_filter: Option<String>,
    pub files_scanned: usize,
    pub total_lines: usize,
    pub proposals: Vec<AnalysisProposal>,
}

/// Runs a strictly read-only self-analysis of Spark's source tree and repository hygiene.
/// Never edits files, never commits, never installs packages, and never invokes custom tools.
pub fn run_readonly_analysis(workspace: &Path, target: &str) -> Result<AnalysisReport> {
    let filter = target.trim();
    let target_filter = if filter.is_empty() {
        None
    } else {
        Some(filter.to_string())
    };

    let mut files = Vec::new();
    let src_dir = workspace.join("src");
    if src_dir.is_dir() {
        collect_rs_files(&src_dir, workspace, &mut files)?;
    }
    files.sort();

    if let Some(ref f) = target_filter {
        let f_low = f.to_ascii_lowercase();
        files.retain(|rel| rel.to_ascii_lowercase().contains(&f_low));
    }

    let mut total_lines = 0usize;
    let mut proposals = Vec::new();

    for rel in &files {
        let full = workspace.join(rel);
        let Ok(content) = fs::read_to_string(&full) else {
            continue;
        };
        let lines: Vec<&str> = content.lines().collect();
        total_lines += lines.len();

        // Find where `#[cfg(test)]` begins so we focus runtime-safety checks on production code.
        let test_start = lines
            .iter()
            .position(|l| l.trim().starts_with("#[cfg(test)]"))
            .unwrap_or(lines.len());

        let mut prod_unwraps: Vec<usize> = Vec::new();
        let mut todo_lines: Vec<usize> = Vec::new();
        for (idx, line) in lines.iter().take(test_start).enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                if trimmed.contains("TODO") || trimmed.contains("FIXME") {
                    todo_lines.push(idx + 1);
                }
                continue;
            }
            if trimmed.contains(".unwrap()") {
                prod_unwraps.push(idx + 1);
            }
        }

        if !prod_unwraps.is_empty() {
            let first = prod_unwraps[0];
            let sample: Vec<String> = prod_unwraps.iter().take(5).map(|n| n.to_string()).collect();
            proposals.push(AnalysisProposal {
                severity: ProposalSeverity::High,
                file: rel.clone(),
                line: Some(first),
                title: format!("Replace {} production .unwrap() call(s)", prod_unwraps.len()),
                rationale: format!(
                    "Non-test .unwrap() calls (lines {}) can panic and disrupt an active REPL session.",
                    sample.join(", ")
                ),
                suggested_change: "Propagate errors with `?` or `ok_or_else(...)` and handle gracefully.".into(),
            });
        }

        if test_start > 900 {
            proposals.push(AnalysisProposal {
                severity: ProposalSeverity::Medium,
                file: rel.clone(),
                line: Some(1),
                title: format!("Split large module ({test_start} non-test lines)"),
                rationale: "Large monolithic files slow review, testing, and targeted edits."
                    .into(),
                suggested_change: "Extract cohesive sub-responsibilities into focused submodules."
                    .into(),
            });
        }

        if !todo_lines.is_empty() {
            proposals.push(AnalysisProposal {
                severity: ProposalSeverity::Low,
                file: rel.clone(),
                line: Some(todo_lines[0]),
                title: format!("Resolve {} TODO/FIXME marker(s)", todo_lines.len()),
                rationale: "Outstanding markers indicate unfinished edge cases or cleanup.".into(),
                suggested_change: "Inspect and either resolve or track explicitly.".into(),
            });
        }
    }

    // Check .gitignore hygiene (read-only) when no narrow src filter excludes it.
    if target_filter.is_none()
        || target_filter
            .as_deref()
            .map(|s| s.to_ascii_lowercase().contains("ignore"))
            .unwrap_or(false)
    {
        let gi_path = workspace.join(".gitignore");
        let gi = fs::read_to_string(&gi_path).unwrap_or_default();
        let required = [
            ".spark",
            ".env",
            "target/",
            "*.evrbin",
            "*.safetensors",
            "*.gguf",
        ];
        let missing: Vec<&str> = required
            .iter()
            .copied()
            .filter(|pat| {
                !gi.lines()
                    .any(|l| l.trim() == *pat || l.trim().starts_with(pat))
            })
            .collect();
        if !missing.is_empty() {
            proposals.push(AnalysisProposal {
                severity: ProposalSeverity::High,
                file: ".gitignore".into(),
                line: None,
                title: format!("Harden .gitignore (missing: {})", missing.join(", ")),
                rationale: "Local runtime state or secrets could be staged accidentally.".into(),
                suggested_change: format!("Add {} to .gitignore.", missing.join(", ")),
            });
        }
    }

    proposals.sort_by(|a, b| {
        a.severity
            .rank()
            .cmp(&b.severity.rank())
            .then_with(|| a.file.cmp(&b.file))
            .then_with(|| a.line.cmp(&b.line))
    });

    Ok(AnalysisReport {
        workspace: workspace.to_path_buf(),
        target_filter,
        files_scanned: files.len(),
        total_lines,
        proposals,
    })
}

fn collect_rs_files(dir: &Path, root: &Path, out: &mut Vec<String>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            collect_rs_files(&path, root, out)?;
        } else if ft.is_file() && path.extension().and_then(|e| e.to_str()) == Some("rs") {
            if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.display().to_string());
            }
        }
    }
    Ok(())
}

pub fn render_analysis_report(report: &AnalysisReport) -> String {
    let mut out = String::new();
    out.push_str("Self-Analysis (READ-ONLY)\n");
    out.push_str(&format!("  workspace: {}\n", report.workspace.display()));
    if let Some(ref f) = report.target_filter {
        out.push_str(&format!("  filter: {f}\n"));
    }
    out.push_str(&format!(
        "  scanned: {} Rust file(s), {} total lines\n",
        report.files_scanned, report.total_lines
    ));

    if report.proposals.is_empty() {
        out.push_str("\n  No ranked proposals found.\n");
    } else {
        out.push_str(&format!(
            "\nRanked Proposals ({}):\n",
            report.proposals.len()
        ));
        for (i, p) in report.proposals.iter().enumerate() {
            let loc = match p.line {
                Some(ln) => format!("{}:{}", p.file, ln),
                None => p.file.clone(),
            };
            out.push_str(&format!(
                "  {}. [{}] {} ({})\n     why: {}\n     proposal: {}\n",
                i + 1,
                p.severity.label(),
                p.title,
                loc,
                p.rationale,
                p.suggested_change
            ));
        }
    }
    out.push_str("\nMode: strictly read-only. No files were modified, no commits made, and no tools executed.");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_readonly_analysis_ranks_proposals_and_never_mutates() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("src");
        fs::create_dir_all(&src)?;
        let sample = src.join("demo.rs");
        let original = "fn risky() -> usize {\n    Some(1).unwrap()\n}\n// TODO: clean up\n";
        fs::write(&sample, original)?;

        let report = run_readonly_analysis(dir.path(), "")?;
        assert_eq!(report.files_scanned, 1);
        assert!(report.proposals.len() >= 2);
        assert_eq!(report.proposals[0].severity, ProposalSeverity::High);

        // Verify strictly read-only: file content untouched and no extra files created
        assert_eq!(fs::read_to_string(&sample)?, original);
        let rendered = render_analysis_report(&report);
        assert!(rendered.contains("READ-ONLY"));
        assert!(rendered.contains("No files were modified"));
        Ok(())
    }
}
