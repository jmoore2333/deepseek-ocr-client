'use strict';

// Retention for queue output folders (<data root>/outputs/queue_*).
//
// Queue folders are the only copy of batch results, so nothing is pruned by
// default: 0 days / 0 runs means unlimited and startup cleanup is off. A policy
// the user saved is applied as saved. Download caches are not pruned here;
// deleting files inside uv's cache by age only corrupts it, uv manages it.

const fs = require('fs');
const path = require('path');

const DAY_MS = 24 * 60 * 60 * 1000;
const QUEUE_RUN_PREFIX = 'queue_';
const MAX_RETENTION_DAYS = 3650;
const MAX_QUEUE_RUNS = 1000;

const DEFAULT_RETENTION_POLICY = Object.freeze({
  outputRetentionDays: 0,
  maxQueueRuns: 0,
  // Kept for settings compatibility; it no longer deletes anything.
  downloadCacheRetentionDays: 0,
  cleanupOnStartup: false
});

function clampInteger(value, fallback, min, max) {
  const numeric = Number.parseInt(value, 10);
  if (!Number.isFinite(numeric)) {
    return fallback;
  }
  return Math.max(min, Math.min(max, numeric));
}

function normalizeRetentionPolicy(input) {
  const source = input && typeof input === 'object' ? input : {};
  return {
    outputRetentionDays: clampInteger(
      source.outputRetentionDays,
      DEFAULT_RETENTION_POLICY.outputRetentionDays,
      0,
      MAX_RETENTION_DAYS
    ),
    maxQueueRuns: clampInteger(
      source.maxQueueRuns,
      DEFAULT_RETENTION_POLICY.maxQueueRuns,
      0,
      MAX_QUEUE_RUNS
    ),
    downloadCacheRetentionDays: clampInteger(
      source.downloadCacheRetentionDays,
      DEFAULT_RETENTION_POLICY.downloadCacheRetentionDays,
      0,
      MAX_RETENTION_DAYS
    ),
    cleanupOnStartup: typeof source.cleanupOnStartup === 'boolean'
      ? source.cleanupOnStartup
      : DEFAULT_RETENTION_POLICY.cleanupOnStartup
  };
}

// Total size of regular files below dirPath. Symlinks are not followed.
function getDirectorySize(dirPath) {
  let total = 0;
  const stack = [dirPath];
  while (stack.length > 0) {
    const current = stack.pop();
    let entries = [];
    try {
      entries = fs.readdirSync(current, { withFileTypes: true });
    } catch (error) {
      continue;
    }
    for (const entry of entries) {
      const fullPath = path.join(current, entry.name);
      try {
        if (entry.isDirectory()) {
          stack.push(fullPath);
        } else if (entry.isFile()) {
          total += fs.statSync(fullPath).size;
        }
      } catch (error) {
        // Best effort: ignore files that disappear while measuring.
      }
    }
  }
  return total;
}

// Queue run folders, newest first.
function listQueueRuns(outputsDir) {
  let entries = [];
  try {
    entries = fs.readdirSync(outputsDir, { withFileTypes: true });
  } catch (error) {
    return [];
  }
  const runs = [];
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith(QUEUE_RUN_PREFIX)) {
      continue;
    }
    const fullPath = path.join(outputsDir, entry.name);
    try {
      runs.push({ fullPath, mtimeMs: fs.statSync(fullPath).mtimeMs });
    } catch (error) {
      // Removed while listing.
    }
  }
  return runs.sort((a, b) => b.mtimeMs - a.mtimeMs);
}

/**
 * Delete queue run folders in outputsDir that are older than
 * outputRetentionDays or beyond the newest maxQueueRuns (0 = unlimited).
 * Other entries in outputsDir are never touched. Returns a report; folders
 * that cannot be deleted are listed in report.errors.
 */
function applyRetentionPolicy(outputsDir, policyInput, { nowMs = Date.now() } = {}) {
  const policy = normalizeRetentionPolicy(policyInput);
  const report = {
    policy,
    removedQueueRuns: 0,
    removedQueueBytes: 0,
    // Download caches are no longer pruned; kept so existing callers keep working.
    removedCacheFiles: 0,
    removedCacheBytes: 0,
    errors: []
  };

  const runs = listQueueRuns(outputsDir);
  const expired = new Set();
  if (policy.outputRetentionDays > 0) {
    const cutoffMs = nowMs - (policy.outputRetentionDays * DAY_MS);
    for (const run of runs) {
      if (run.mtimeMs < cutoffMs) {
        expired.add(run);
      }
    }
  }
  if (policy.maxQueueRuns > 0) {
    for (const run of runs.slice(policy.maxQueueRuns)) {
      expired.add(run);
    }
  }

  for (const run of expired) {
    const size = getDirectorySize(run.fullPath);
    try {
      fs.rmSync(run.fullPath, { recursive: true, force: true });
      report.removedQueueRuns += 1;
      report.removedQueueBytes += size;
    } catch (error) {
      report.errors.push(`${run.fullPath}: ${error.message}`);
    }
  }
  return report;
}

module.exports = {
  DEFAULT_RETENTION_POLICY,
  applyRetentionPolicy,
  getDirectorySize,
  normalizeRetentionPolicy
};
