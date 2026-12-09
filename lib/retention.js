'use strict';

// Retention for run folders: <data root>/outputs/queue_* (one per queue run)
// and outputs/single_* (one per single OCR).
//
// Run folders are the only copy of the results, so nothing is ever deleted
// unless the user saw the exact list and confirmed it:
// - The default policy keeps everything (0 days / 0 runs = unlimited) and
//   never cleans up on startup.
// - A manual cleanup is two steps: previewRetentionCleanup() lists the runs
//   the criteria select; applyConfirmedCleanup() deletes only the confirmed
//   run ids that still exist, are still real run folders directly inside
//   the outputs folder and still match the criteria.
// - Startup cleanup runs only for a policy whose startup cleanup the user
//   confirmed for exactly its current limits (schema 2). Policies saved by
//   2.0.x ({cleanupOnStartup: true} without a confirmation) never delete
//   anything at startup; their limits are kept as pre-filled values.
// Nothing but those run folders is ever touched (not the files 2.0 left
// loose in outputs/), symlinks are never
// followed, and download caches are not managed here (uv manages its cache).

const fs = require('fs');
const path = require('path');

const DAY_MS = 24 * 60 * 60 * 1000;
const RUN_PREFIXES = Object.freeze(['queue_', 'single_']);
const MAX_RETENTION_DAYS = 3650;
const MAX_QUEUE_RUNS = 1000;
const MAX_CONFIRMED_RUN_IDS = 100000;
const RETENTION_POLICY_SCHEMA_VERSION = 2;

const DEFAULT_RETENTION_POLICY = Object.freeze({
  schemaVersion: RETENTION_POLICY_SCHEMA_VERSION,
  outputRetentionDays: 0,
  maxQueueRuns: 0,
  cleanupOnStartup: false,
  startupCleanupConfirmedAt: null,
  startupCleanupConfirmedFor: null
});

function clampInteger(value, fallback, min, max) {
  const numeric = typeof value === 'number' ? Math.trunc(value) : Number.parseInt(value, 10);
  if (!Number.isFinite(numeric)) {
    return fallback;
  }
  return Math.max(min, Math.min(max, numeric));
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

// The two limits that decide which runs a cleanup selects (0 = unlimited).
function normalizeRetentionCriteria(input, fallback = DEFAULT_RETENTION_POLICY) {
  const source = isPlainObject(input) ? input : {};
  const base = isPlainObject(fallback) ? fallback : DEFAULT_RETENTION_POLICY;
  return {
    outputRetentionDays: clampInteger(
      source.outputRetentionDays,
      clampInteger(base.outputRetentionDays, 0, 0, MAX_RETENTION_DAYS),
      0,
      MAX_RETENTION_DAYS
    ),
    maxQueueRuns: clampInteger(
      source.maxQueueRuns,
      clampInteger(base.maxQueueRuns, 0, 0, MAX_QUEUE_RUNS),
      0,
      MAX_QUEUE_RUNS
    )
  };
}

function isUnlimited(criteria) {
  return criteria.outputRetentionDays === 0 && criteria.maxQueueRuns === 0;
}

function isValidTimestamp(value) {
  return typeof value === 'string' && value.length <= 64 && Number.isFinite(Date.parse(value));
}

// The results folder a startup cleanup was confirmed for, compared the way
// the default disks compare names (case-insensitively on macOS and Windows).
function isSameOutputsDir(confirmedDir, outputsDir, platform = process.platform) {
  if (typeof confirmedDir !== 'string' || !confirmedDir || typeof outputsDir !== 'string' || !outputsDir) {
    return false;
  }
  const pathApi = platform === 'win32' ? path.win32 : path.posix;
  const fold = (value) => (platform === 'win32' || platform === 'darwin' ? value.toLowerCase() : value);
  return fold(pathApi.resolve(confirmedDir)) === fold(pathApi.resolve(outputsDir));
}

// The confirmed results folder of a stored confirmation, or {} without one.
function confirmedOutputsDir(confirmed) {
  return isPlainObject(confirmed) && typeof confirmed.outputsDir === 'string' && confirmed.outputsDir
    ? { outputsDir: confirmed.outputsDir }
    : {};
}

// True only for a schema-2 policy whose startup cleanup the user confirmed
// for exactly the limits it has now and, when outputsDir is given, for that
// results folder (the data folder can differ between launches).
function isStartupCleanupConfirmed(stored, { outputsDir = null, platform = process.platform } = {}) {
  if (!isPlainObject(stored) || stored.cleanupOnStartup !== true) {
    return false;
  }
  if (clampInteger(stored.schemaVersion, 0, 0, Number.MAX_SAFE_INTEGER) < RETENTION_POLICY_SCHEMA_VERSION) {
    return false;
  }
  if (!isValidTimestamp(stored.startupCleanupConfirmedAt) || !isPlainObject(stored.startupCleanupConfirmedFor)) {
    return false;
  }
  const current = normalizeRetentionCriteria(stored);
  const confirmed = stored.startupCleanupConfirmedFor;
  return confirmed.outputRetentionDays === current.outputRetentionDays
    && confirmed.maxQueueRuns === current.maxQueueRuns
    && (outputsDir === null || isSameOutputsDir(confirmed.outputsDir, outputsDir, platform));
}

/**
 * The effective policy for a stored retention-policy.json value (any version).
 * cleanupOnStartup is true only when it was confirmed for the current limits
 * (and for options.outputsDir, when given); a request for startup cleanup that
 * lacks that confirmation (a 2.0.x policy, limits changed elsewhere, another
 * results folder) is reported as startupCleanupNeedsConfirmation.
 */
function readRetentionPolicy(stored, options = {}) {
  const criteria = normalizeRetentionCriteria(stored);
  const confirmed = isStartupCleanupConfirmed(stored, options);
  return {
    policy: {
      schemaVersion: RETENTION_POLICY_SCHEMA_VERSION,
      ...criteria,
      cleanupOnStartup: confirmed,
      startupCleanupConfirmedAt: confirmed ? stored.startupCleanupConfirmedAt : null,
      startupCleanupConfirmedFor: confirmed
        ? { ...criteria, ...confirmedOutputsDir(stored.startupCleanupConfirmedFor) }
        : null
    },
    startupCleanupNeedsConfirmation: isPlainObject(stored) && stored.cleanupOnStartup === true && !confirmed
  };
}

function normalizeRetentionPolicy(stored) {
  return readRetentionPolicy(stored).policy;
}

/**
 * The policy to store for a save request from the UI:
 * {outputRetentionDays, maxQueueRuns, cleanupOnStartup, confirmStartupCleanup}.
 * Turning startup cleanup on needs confirmStartupCleanup === true, unless the
 * stored policy is already confirmed for the same limits and results folder.
 * The confirmation records outputsDir, the results folder the dialog named.
 * Returns {ok: true, policy} or {ok: false, errorCode, error}.
 */
function prepareRetentionPolicyUpdate(stored, request, { now = new Date(), outputsDir = null, platform = process.platform } = {}) {
  const source = isPlainObject(request) ? request : {};
  const criteria = normalizeRetentionCriteria(source, readRetentionPolicy(stored).policy);
  const forFolder = typeof outputsDir === 'string' && outputsDir ? { outputsDir } : {};
  const policy = {
    schemaVersion: RETENTION_POLICY_SCHEMA_VERSION,
    ...criteria,
    cleanupOnStartup: false,
    startupCleanupConfirmedAt: null,
    startupCleanupConfirmedFor: null
  };
  if (source.cleanupOnStartup !== true) {
    return { ok: true, policy };
  }
  if (source.confirmStartupCleanup === true) {
    return {
      ok: true,
      policy: {
        ...policy,
        cleanupOnStartup: true,
        startupCleanupConfirmedAt: now.toISOString(),
        startupCleanupConfirmedFor: { ...criteria, ...forFolder }
      }
    };
  }
  const previous = readRetentionPolicy(stored, { outputsDir, platform }).policy;
  if (previous.cleanupOnStartup
    && previous.outputRetentionDays === criteria.outputRetentionDays
    && previous.maxQueueRuns === criteria.maxQueueRuns) {
    return {
      ok: true,
      policy: {
        ...policy,
        cleanupOnStartup: true,
        startupCleanupConfirmedAt: previous.startupCleanupConfirmedAt,
        startupCleanupConfirmedFor: { ...criteria, ...confirmedOutputsDir(previous.startupCleanupConfirmedFor) }
      }
    };
  }
  return {
    ok: false,
    errorCode: 'startup_cleanup_unconfirmed',
    error: 'Startup cleanup must be confirmed for these limits before it can be turned on.'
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

// A run id is the bare folder name of a run (queue_… or single_…): no
// separators, no NUL.
function isRunId(value) {
  return typeof value === 'string'
    && value.length <= 255
    && RUN_PREFIXES.some((prefix) => value.length > prefix.length && value.startsWith(prefix))
    && !/[/\\\0]/.test(value)
    && path.basename(value) === value;
}

// Real run folders directly inside outputsDir (symlinks and files are not
// runs), newest first.
function listRuns(outputsDir) {
  let entries = [];
  try {
    entries = fs.readdirSync(outputsDir, { withFileTypes: true });
  } catch (error) {
    return [];
  }
  const runs = [];
  for (const entry of entries) {
    if (!entry.isDirectory() || !isRunId(entry.name)) {
      continue;
    }
    const fullPath = path.join(outputsDir, entry.name);
    try {
      const stats = fs.lstatSync(fullPath);
      if (stats.isDirectory() && !stats.isSymbolicLink()) {
        runs.push({ id: entry.name, fullPath, mtimeMs: stats.mtimeMs });
      }
    } catch (error) {
      // Removed while listing.
    }
  }
  return runs.sort((a, b) => (b.mtimeMs - a.mtimeMs) || a.id.localeCompare(b.id));
}

// Runs (from listRuns) the criteria select, with the reasons why.
function selectExpiredRuns(runs, criteria, nowMs) {
  const reasons = new Map();
  const add = (run, reason) => {
    const list = reasons.get(run.id) || [];
    list.push(reason);
    reasons.set(run.id, list);
  };
  if (criteria.outputRetentionDays > 0) {
    const cutoffMs = nowMs - (criteria.outputRetentionDays * DAY_MS);
    for (const run of runs) {
      if (run.mtimeMs < cutoffMs) {
        add(run, 'older-than-limit');
      }
    }
  }
  if (criteria.maxQueueRuns > 0) {
    for (const run of runs.slice(criteria.maxQueueRuns)) {
      add(run, 'beyond-run-limit');
    }
  }
  return reasons;
}

/**
 * The runs a cleanup with these criteria would delete now, oldest first:
 * {outputsDir, criteria, unlimited, scannedRuns, keptRuns, totalBytes,
 *  runs: [{id, modifiedAt, mtimeMs, sizeBytes, reasons}]}. Deletes nothing.
 */
function previewRetentionCleanup(outputsDir, criteriaInput, { nowMs = Date.now() } = {}) {
  const criteria = normalizeRetentionCriteria(criteriaInput);
  const runs = listRuns(outputsDir);
  const expired = selectExpiredRuns(runs, criteria, nowMs);
  const selected = runs
    .filter((run) => expired.has(run.id))
    .reverse()
    .map((run) => ({
      id: run.id,
      modifiedAt: new Date(run.mtimeMs).toISOString(),
      mtimeMs: run.mtimeMs,
      sizeBytes: getDirectorySize(run.fullPath),
      reasons: expired.get(run.id)
    }));
  return {
    outputsDir,
    criteria,
    unlimited: isUnlimited(criteria),
    scannedRuns: runs.length,
    keptRuns: runs.length - selected.length,
    totalBytes: selected.reduce((sum, run) => sum + run.sizeBytes, 0),
    runs: selected
  };
}

/**
 * Delete the confirmed runs. A run id is deleted only if it is a run
 * folder name (queue_… or single_…), the folder still exists directly inside outputsDir as a real
 * directory (not a symlink) and the criteria still select it now; every other
 * id is reported in skipped[] and left alone. Returns
 * {criteria, removed: [{id, sizeBytes}], skipped: [{id, reason}],
 *  errors: [{id, message}], removedQueueRuns, removedQueueBytes}.
 */
function applyConfirmedCleanup(outputsDir, criteriaInput, runIds, { nowMs = Date.now() } = {}) {
  const criteria = normalizeRetentionCriteria(criteriaInput);
  const report = {
    criteria,
    removed: [],
    skipped: [],
    errors: [],
    removedQueueRuns: 0,
    removedQueueBytes: 0
  };
  if (!Array.isArray(runIds)) {
    return report;
  }
  const runs = listRuns(outputsDir);
  const byId = new Map(runs.map((run) => [run.id, run]));
  const expired = selectExpiredRuns(runs, criteria, nowMs);
  const seen = new Set();

  for (const runId of runIds.slice(0, MAX_CONFIRMED_RUN_IDS)) {
    if (!isRunId(runId)) {
      report.skipped.push({ id: String(runId).slice(0, 255), reason: 'not-a-run' });
      continue;
    }
    if (seen.has(runId)) {
      continue;
    }
    seen.add(runId);
    const run = byId.get(runId);
    if (!run) {
      report.skipped.push({ id: runId, reason: 'not-found' });
      continue;
    }
    if (!expired.has(runId)) {
      report.skipped.push({ id: runId, reason: 'no-longer-matches' });
      continue;
    }
    try {
      // Re-check right before deleting: still a real directory in outputsDir.
      const stats = fs.lstatSync(run.fullPath);
      if (!stats.isDirectory() || stats.isSymbolicLink()) {
        report.skipped.push({ id: runId, reason: 'not-found' });
        continue;
      }
      const sizeBytes = getDirectorySize(run.fullPath);
      fs.rmSync(run.fullPath, { recursive: true, force: true });
      report.removed.push({ id: runId, sizeBytes });
      report.removedQueueRuns += 1;
      report.removedQueueBytes += sizeBytes;
    } catch (error) {
      report.errors.push({ id: runId, message: error.message });
    }
  }
  return report;
}

/**
 * Startup cleanup for the stored policy. Deletes the runs the policy selects
 * only when the user confirmed startup cleanup for its current limits and for
 * this outputsDir; otherwise deletes nothing. Returns
 * {ran, startupCleanupNeedsConfirmation, preview, report}.
 */
function runStartupCleanup(outputsDir, stored, { nowMs = Date.now(), platform = process.platform } = {}) {
  const { policy, startupCleanupNeedsConfirmation } = readRetentionPolicy(stored, { outputsDir, platform });
  if (!policy.cleanupOnStartup || isUnlimited(policy)) {
    return { ran: false, startupCleanupNeedsConfirmation, preview: null, report: null };
  }
  const preview = previewRetentionCleanup(outputsDir, policy, { nowMs });
  const report = applyConfirmedCleanup(outputsDir, policy, preview.runs.map((run) => run.id), { nowMs });
  return { ran: true, startupCleanupNeedsConfirmation: false, preview, report };
}

module.exports = {
  DEFAULT_RETENTION_POLICY,
  MAX_QUEUE_RUNS,
  MAX_RETENTION_DAYS,
  RETENTION_POLICY_SCHEMA_VERSION,
  applyConfirmedCleanup,
  getDirectorySize,
  isRunId,
  isSameOutputsDir,
  isStartupCleanupConfirmed,
  listRuns,
  normalizeRetentionCriteria,
  normalizeRetentionPolicy,
  prepareRetentionPolicyUpdate,
  previewRetentionCleanup,
  readRetentionPolicy,
  runStartupCleanup
};
