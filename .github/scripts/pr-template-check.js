'use strict';

const MARKER = '<!-- areal-pr-template-check -->';
const EXEMPT_ASSOCIATIONS = new Set(['OWNER', 'MEMBER', 'COLLABORATOR']);

const PLACEHOLDER_RE =
  /^(?:n\/?a|none|todo|tbd|nil|null|empty|nothing|no|skip|skipped|-+|\.+)$/i;
const NO_RESULTS_RE =
  /^(?:(?:validation|training|eval|evaluation|benchmark|test|tests|results?)\s+)?(?:not\s+(?:run|tested|applicable|available|provided|needed)|no\s+(?:validation\s+|training\s+)?(?:results?|data|metrics|curves?)(?:\s+yet)?|pending|coming\s+soon|will\s+(?:add|update)\s+later)\.?$/i;

const RECOGNIZED_TYPES = new Map([
  ['bug fix', 'bugfix'],
  ['new feature', 'feature'],
  ['breaking change', 'breaking'],
  ['documentation update', 'docs'],
  ['refactoring', 'refactor'],
  ['performance improvement', 'perf'],
  ['test coverage improvement', 'test'],
]);

const KNOWN_TITLE_TYPES = new Set([
  'feat',
  'fix',
  'docs',
  'gov',
  'style',
  'refactor',
  'perf',
  'test',
  'build',
  'ci',
  'chore',
  'revert',
]);

function stripHtmlComments(text) {
  return text.replace(/<!--[\s\S]*?-->/g, '');
}

// Single block-aware pass that removes fenced code blocks and HTML comments
// together so comment delimiters inside code fences cannot corrupt later lines.
function stripCodeAndComments(text) {
  const lines = text.split('\n');
  const kept = [];
  let fence = null;
  let inComment = false;

  for (const line of lines) {
    if (!inComment) {
      if (!fence) {
        const openMatch = line.match(/^ {0,3}(`{3,}|~{3,})/);
        if (openMatch) {
          fence = openMatch[1];
          continue;
        }
      } else {
        const closeRe = new RegExp(`^ {0,3}${fence[0]}{${fence.length},}\\s*$`);
        if (closeRe.test(line)) {
          fence = null;
        }
        continue;
      }
    }

    let visibleLine = line;
    if (inComment) {
      const endIdx = line.indexOf('-->');
      if (endIdx === -1) continue;
      inComment = false;
      visibleLine = line.slice(endIdx + 3);
    }
    while (true) {
      const startIdx = visibleLine.indexOf('<!--');
      if (startIdx === -1) break;
      const endIdx = visibleLine.indexOf('-->', startIdx + 4);
      if (endIdx === -1) {
        visibleLine = visibleLine.slice(0, startIdx);
        inComment = true;
        break;
      }
      visibleLine =
        visibleLine.slice(0, startIdx) + visibleLine.slice(endIdx + 3);
    }
    kept.push(visibleLine);
  }
  return kept.join('\n');
}

// Extract section body under an ATX heading of given rank (2 for ##, 3 for ###),
// allowing 0-3 leading spaces per CommonMark, preserving nested subheadings and
// horizontal rules, and ignoring headings inside code fences or HTML comments.
function extractSection(text, headingRegex, level) {
  const lines = text.split('\n');
  let inComment = false;
  let fence = null;
  let collecting = false;
  const collected = [];

  for (const line of lines) {
    if (!inComment) {
      if (!fence) {
        const openMatch = line.match(/^ {0,3}(`{3,}|~{3,})/);
        if (openMatch) {
          fence = openMatch[1];
          if (collecting) collected.push(line);
          continue;
        }
      } else {
        const closeRe = new RegExp(`^ {0,3}${fence[0]}{${fence.length},}\\s*$`);
        if (closeRe.test(line)) {
          fence = null;
        }
        if (collecting) collected.push(line);
        continue;
      }
    }

    let visibleLine = line;
    if (inComment) {
      const endIdx = line.indexOf('-->');
      if (endIdx === -1) {
        if (collecting) collected.push(line);
        continue;
      }
      inComment = false;
      visibleLine = line.slice(endIdx + 3);
    }
    while (true) {
      const startIdx = visibleLine.indexOf('<!--');
      if (startIdx === -1) break;
      const endIdx = visibleLine.indexOf('-->', startIdx + 4);
      if (endIdx === -1) {
        visibleLine = visibleLine.slice(0, startIdx);
        inComment = true;
        break;
      }
      visibleLine =
        visibleLine.slice(0, startIdx) + visibleLine.slice(endIdx + 3);
    }

    const headingMatch = visibleLine.match(/^ {0,3}(#{1,6})\s+(.+?)\s*#*$/);
    if (!collecting) {
      if (
        headingMatch &&
        headingMatch[1].length === level &&
        headingRegex.test(headingMatch[2].trim())
      ) {
        collecting = true;
      }
    } else {
      if (headingMatch && headingMatch[1].length <= level) {
        break;
      }
      collected.push(line);
    }
  }

  return collected.join('\n');
}

function cleanBodyText(text) {
  return stripHtmlComments(text)
    // Remove nested heading lines so empty subheadings do not count as body content.
    .replace(/^ {0,3}#{1,6}\s+.*$/gm, '')
    .replace(/^[\s>*#-]+/gm, '')
    .replace(/[`*_~]/g, '')
    .trim();
}

function hasValidationEvidence(sectionText) {
  const withoutComments = stripHtmlComments(sectionText);

  // Images (markdown or HTML) or URLs count as evidence (e.g., training curves, logs).
  if (
    /!\[[^\]]*\]\([^)]+\)|<img\s[^>]*src=|https?:\/\/\S+/i.test(withoutComments)
  ) {
    return true;
  }

  const cleaned = cleanBodyText(withoutComments);
  if (!cleaned || PLACEHOLDER_RE.test(cleaned) || NO_RESULTS_RE.test(cleaned)) {
    return false;
  }

  // Accept concise numeric metrics like "Reward: 0.3 -> 0.8" or "GSM8K +2.1%",
  // while ignoring digits embedded inside identifiers like "GSM8K".
  const hasStandaloneNumber =
    /(?:^|[\s:=→>←<+\-/(])[-+]?\d+(?:\.\d+)?%?(?=$|[\s,;)%/→>←<\-])/.test(
      cleaned,
    );
  if (hasStandaloneNumber && /[A-Za-z\u4e00-\u9fff]/.test(cleaned)) {
    return true;
  }

  return cleaned.replace(/\s+/g, '').length >= 15;
}

function hasBugExplanation(sectionText) {
  const withoutComments = stripHtmlComments(sectionText);
  // Do not let bare URLs or GitHub-style www. autolinks satisfy bug explanations.
  const withoutUrls = withoutComments.replace(/(?:https?:\/\/|www\.)\S+/gi, '');
  const cleaned = cleanBodyText(withoutUrls);
  if (!cleaned || PLACEHOLDER_RE.test(cleaned) || NO_RESULTS_RE.test(cleaned)) {
    return false;
  }
  return (
    cleaned.replace(/\s+/g, '').length >= 5 &&
    /[A-Za-z\u4e00-\u9fff]/.test(cleaned)
  );
}

/**
 * Evaluate a GitHub Pull Request object against AReaL's PR template policy.
 *
 * Returns:
 * - { status: 'closed', reason, failures: [] } -> PR is not open; take no action
 * - { status: 'exempt', reason, failures: [] } -> draft / bot / maintainer; clean warnings
 * - { status: 'pass', reason: 'ok', failures: [] } -> valid; clean warnings
 * - { status: 'fail', reason: 'missing_required_sections', failures: [...] } -> warn & fail
 */
function evaluatePullRequest(pr) {
  if (pr.state !== 'open') {
    return { status: 'closed', reason: `state: ${pr.state}`, failures: [] };
  }

  const authorAssociation = pr.author_association || '';
  const isBot = Boolean(pr.user && pr.user.type === 'Bot');
  if (pr.draft || isBot || EXEMPT_ASSOCIATIONS.has(authorAssociation)) {
    const reason = pr.draft
      ? 'draft PR'
      : isBot
        ? 'bot author'
        : authorAssociation;
    return { status: 'exempt', reason, failures: [] };
  }

  const body = (pr.body || '').replace(/\r\n/g, '\n');
  const title = (pr.title || '').trim();

  // Parse checked boxes strictly inside "## Type of Change".
  const typeSection = extractSection(body, /^Type of Change$/i, 2);
  const visibleTypeSection = stripCodeAndComments(typeSection);

  const checkedTypes = new Set();
  for (const line of visibleTypeSection.split('\n')) {
    // Allow 0-3 leading spaces only so 4-space indented code blocks are ignored.
    const match = line.match(/^ {0,3}[-*]\s*\[[xX]\]\s*(.+?)\s*$/);
    if (!match) continue;
    const normalizedLabel = match[1]
      .replace(/^[^\p{L}\p{N}]+/u, '')
      .trim()
      .toLowerCase();
    const mapped = RECOGNIZED_TYPES.get(normalizedLabel);
    if (mapped) {
      checkedTypes.add(mapped);
    }
  }

  const titleTypeMatch = title.match(/^([a-z]+)(?:\([^)]*\))?!?:/i);
  const titleType = titleTypeMatch ? titleTypeMatch[1].toLowerCase() : '';

  // Explicit feat:/fix: title prefixes are never suppressed by orthogonal checkboxes
  // such as "Breaking change".
  const isFeature = checkedTypes.has('feature') || titleType === 'feat';
  const isBugFix = checkedTypes.has('bugfix') || titleType === 'fix';
  const isClassified =
    checkedTypes.size > 0 || KNOWN_TITLE_TYPES.has(titleType);

  const failures = [];

  if (!isClassified) {
    failures.push(
      '- **Unclassified PR**: Please select the appropriate item in `## Type of Change` (or use a Conventional Commit PR title prefix such as `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).',
    );
  }

  if (isFeature) {
    const validationSection = extractSection(
      body,
      /^(?:Validation|Training) Results(?:\s*\([^)]*\))?$/i,
      2,
    );
    if (!hasValidationEvidence(validationSection)) {
      failures.push(
        '- **✨ New feature**: Missing validation results under `## Validation Results (Required for New Features)`. Please provide training curves/metrics/logs (if training behavior is affected) or integration test / benchmark results (for infrastructure, SDK, or tooling changes).',
      );
    }
  }

  if (isBugFix) {
    const bugSection = extractSection(
      body,
      /^Bug Manifestation(?:\s*&\s*Discovery)?(?:\s*\([^)]*\))?$/i,
      2,
    );
    const symptomsSection = extractSection(
      bugSection,
      /^Symptoms(?:\s*\/\s*Manifestation)?$/i,
      3,
    );
    const discoverySection = extractSection(
      bugSection,
      /^How It Was Discovered(?:\s*&\s*Reproduced)?$/i,
      3,
    );

    if (!hasBugExplanation(symptomsSection)) {
      failures.push(
        '- **🐛 Bug fix (Symptoms / Manifestation)**: Missing description under `### Symptoms / Manifestation` inside `## Bug Manifestation & Discovery (Required for Bug Fixes)`. Please describe the error, wrong behavior, or abnormal metric.',
      );
    }
    if (!hasBugExplanation(discoverySection)) {
      failures.push(
        '- **🐛 Bug fix (Discovery & Reproduction)**: Missing description under `### How It Was Discovered & Reproduced` inside `## Bug Manifestation & Discovery (Required for Bug Fixes)`. Please explain how the bug was found and how to reproduce it.',
      );
    }
  }

  if (failures.length > 0) {
    return { status: 'fail', reason: 'missing_required_sections', failures };
  }
  return { status: 'pass', reason: 'ok', failures: [] };
}

function buildWarningComment(failures) {
  return [
    MARKER,
    '### ⚠️ Missing Required PR Information',
    '',
    'This PR is missing required details based on its change type:',
    '',
    ...failures,
    '',
    '> **Note:** Please update the PR description with the required information above. **PRs without these required details may be closed by maintainers.**',
  ].join('\n');
}

module.exports = {
  MARKER,
  EXEMPT_ASSOCIATIONS,
  evaluatePullRequest,
  buildWarningComment,
};
