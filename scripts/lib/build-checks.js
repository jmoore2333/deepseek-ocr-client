'use strict';
// Pure helpers for the packaging hooks, dist.js and the build smoke tests.
// Build-time only: scripts/ is not part of the packaged app. Nothing here touches
// the file system or spawns processes, so every function is unit-testable.

const SEMVER = String.raw`v?(\d+\.\d+\.\d+)`;

// The uv version pinned by scripts/download-uv.sh. Accepts the forms the script
// has used or may use: UV_VERSION="${1:-0.6.6}", UV_VERSION=0.9.5,
// readonly UV_VERSION="0.9.5", DEFAULT_UV_VERSION='0.9.5'. Returns null when the
// script pins nothing (callers then skip the version check with a warning).
function parsePinnedUvVersionFromShell(scriptText) {
  const pattern = new RegExp(
    String.raw`^[ \t]*(?:(?:readonly|export|local|declare(?:[ \t]+-\w+)*)[ \t]+)?` +
      String.raw`[A-Za-z_]*UV_VERSION[A-Za-z_]*=(["']?)(?:\$\{[A-Za-z0-9_]+:-)?` +
      SEMVER,
    'm'
  );
  const match = pattern.exec(String(scriptText || ''));
  return match ? match[2] : null;
}

// Same for scripts/download-uv.ps1: [string]$UvVersion = "0.6.6", $UV_VERSION = '0.9.5'.
function parsePinnedUvVersionFromPowerShell(scriptText) {
  const pattern = new RegExp(String.raw`\$[A-Za-z_]*uv_?version[A-Za-z_]*\s*=\s*["']` + SEMVER + `["']`, 'i');
  const match = pattern.exec(String(scriptText || ''));
  return match ? match[1] : null;
}

// "uv 0.6.6 (c1a0bb85e 2025-03-12)" -> "0.6.6"
function parseUvVersionOutput(output) {
  const match = /\buv\s+v?(\d+\.\d+\.\d+)/.exec(String(output || ''));
  return match ? match[1] : null;
}

function uvBinaryName(platform) {
  return platform === 'win32' ? 'uv.exe' : 'uv';
}

function expectedExecutableFormat(platform) {
  if (platform === 'darwin' || platform === 'mas') return 'mach-o';
  if (platform === 'win32') return 'pe';
  if (platform === 'linux') return 'elf';
  return null;
}

const MACHO_CPU_TYPES = { 0x0100000c: 'arm64', 0x01000007: 'x64', 0x00000007: 'ia32' };
const ELF_MACHINES = { 0x3e: 'x64', 0xb7: 'arm64', 0x03: 'ia32', 0x28: 'armv7l' };
const PE_MACHINES = { 0x8664: 'x64', 0xaa64: 'arm64', 0x014c: 'ia32' };

// Identifies an executable from its first bytes (4 KiB is plenty).
// Returns { format: 'mach-o' | 'elf' | 'pe' | 'unknown', arch }.
function detectExecutableFormat(buffer) {
  const unknown = { format: 'unknown', arch: 'unknown' };
  if (!Buffer.isBuffer(buffer) || buffer.length < 20) {
    return unknown;
  }
  const magicLE = buffer.readUInt32LE(0);
  const magicBE = buffer.readUInt32BE(0);
  if (magicLE === 0xfeedfacf || magicLE === 0xfeedface) {
    return { format: 'mach-o', arch: MACHO_CPU_TYPES[buffer.readUInt32LE(4)] || 'unknown' };
  }
  if (magicBE === 0xcafebabe) {
    return { format: 'mach-o', arch: 'universal' };
  }
  if (magicBE === 0x7f454c46) {
    const littleEndian = buffer[5] !== 2;
    const machine = littleEndian ? buffer.readUInt16LE(18) : buffer.readUInt16BE(18);
    return { format: 'elf', arch: ELF_MACHINES[machine] || 'unknown' };
  }
  if (buffer[0] === 0x4d && buffer[1] === 0x5a && buffer.length >= 0x40) {
    const peOffset = buffer.readUInt32LE(0x3c);
    if (peOffset + 6 <= buffer.length && buffer.readUInt32BE(peOffset) === 0x50450000) {
      return { format: 'pe', arch: PE_MACHINES[buffer.readUInt16LE(peOffset + 4)] || 'unknown' };
    }
    return { format: 'pe', arch: 'unknown' };
  }
  return unknown;
}

// Problems (strings) with an executable built for `platform`/`arch`.
function describeExecutableMismatch(detected, platform, arch) {
  const expectedFormat = expectedExecutableFormat(platform);
  if (!expectedFormat) {
    return [`unsupported target platform ${platform}`];
  }
  if (detected.format !== expectedFormat) {
    return [`is a ${detected.format} file, but ${platform} needs ${expectedFormat}`];
  }
  if (detected.arch === arch || (detected.format === 'mach-o' && detected.arch === 'universal')) {
    return [];
  }
  return [`is built for ${detected.arch}, but the target architecture is ${arch}`];
}

// True for Python bytecode: anything inside __pycache__, and *.pyc / *.pyo files.
// Bytecode embeds the builder's absolute source paths and must not ship.
function isPythonBytecodePath(relativePath) {
  const normalized = String(relativePath).replace(/\\/g, '/');
  return /(^|\/)__pycache__(\/|$)/.test(normalized) || /\.py[co]$/i.test(normalized);
}

function escapeRegExp(value) {
  return String(value).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// Reads a <string> value from an XML property list (electron-builder writes XML plists).
function readPlistString(plistXml, key) {
  const pattern = new RegExp(`<key>${escapeRegExp(key)}</key>\\s*<string>([^<]*)</string>`);
  const match = pattern.exec(String(plistXml || ''));
  return match ? match[1] : null;
}

// Messages codesign/spctl print for a broken seal. Gatekeeper turns these into the
// "is damaged and can't be opened" dialog, which offers no way to open the app.
const BROKEN_SIGNATURE_MARKERS = [
  'damaged',
  'a sealed resource is missing or invalid',
  'code has no resources but signature indicates they must be present',
  'invalid signature',
  'code object is not signed at all',
  'nested code is modified or invalid',
  'resource fork, finder information, or similar detritus not allowed',
  'invalid info.plist',
  'code or signature have been modified'
];

// Classifies `spctl -a -vv <app>` output. An ad-hoc signed, unnotarized app is
// expected to be 'rejected' (the ordinary unidentified-developer prompt, which
// offers "Open Anyway"); 'accepted' happens on machines with assessments disabled
// or for notarized builds; 'damaged' is the failure this project must never ship.
function classifySpctlOutput(output) {
  const text = String(output || '').toLowerCase();
  if (BROKEN_SIGNATURE_MARKERS.some((marker) => text.includes(marker))) {
    return 'damaged';
  }
  if (/:\s*rejected\b/.test(text)) {
    return 'rejected';
  }
  if (/:\s*accepted\b/.test(text)) {
    return 'accepted';
  }
  return 'unknown';
}

// electron-builder flips Electron fuses AFTER the afterPack hook (v25+), which
// invalidates an ad-hoc seal made there unless @electron/fuses re-seals the app
// (resetAdHocDarwinSignature) or electron-builder signs it afterwards.
// Returns 'ok', 'warn' (signing may happen later, cannot tell) or 'error'.
function assessFuseFlipAfterSeal(buildConfig, env) {
  const fuses = buildConfig && buildConfig.electronFuses;
  if (!fuses || fuses.resetAdHocDarwinSignature === true) {
    return 'ok';
  }
  const macIdentity = buildConfig.mac ? buildConfig.mac.identity : undefined;
  if (macIdentity === '-') {
    return 'ok';
  }
  const signingPossible =
    Boolean(env.CSC_LINK) ||
    Boolean(env.CSC_NAME) ||
    (typeof macIdentity === 'string' && macIdentity.length > 0) ||
    String(env.CSC_IDENTITY_AUTO_DISCOVERY).toLowerCase() !== 'false';
  return signingPossible ? 'warn' : 'error';
}

// "DeepSeek-OCR-2-Client-${version}-${os}-${arch}.${ext}" -> "DeepSeek-OCR-2-Client-2.1.0-"
function artifactPrefixFromPattern(pattern, version) {
  const text = String(pattern || '');
  const osIndex = text.indexOf('${os}');
  if (osIndex < 0 || !text.includes('${version}')) {
    throw new Error(`artifactName must contain \${version} and \${os}: ${text}`);
  }
  const prefix = text.slice(0, osIndex).split('${version}').join(version);
  if (prefix.includes('${')) {
    throw new Error(`artifactName has an unsupported macro before \${os}: ${text}`);
  }
  return prefix;
}

const INSTALLER_EXTENSIONS = ['.dmg', '.exe', '.deb', '.appimage', '.rpm', '.zip', '.tar.gz', '.snap'];

function isInstallerFileName(name) {
  const lower = String(name).toLowerCase();
  return INSTALLER_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

// Files electron-builder writes for its auto-updater. The app has no updater, so
// none of these may be produced or shipped.
function isUpdateMetadataFileName(name) {
  const lower = String(name).toLowerCase();
  return lower.endsWith('.blockmap') || /^latest(-[a-z0-9]+)?\.yml$/.test(lower) || lower === 'app-update.yml';
}

// SHA256SUMS format understood by `sha256sum -c` and `shasum -a 256 -c`: bare file
// names (never paths), sorted for reproducibility.
function formatSha256Sums(entries) {
  return [...entries]
    .map(({ name, sha256 }) => {
      if (!/^[0-9a-f]{64}$/.test(String(sha256))) {
        throw new Error(`invalid sha256 for ${name}`);
      }
      if (!name || /[\\/]/.test(name) || name === '.' || name === '..') {
        throw new Error(`checksum entries must be bare file names: ${name}`);
      }
      return { name, sha256 };
    })
    .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
    .map(({ name, sha256 }) => `${sha256}  ${name}\n`)
    .join('');
}

function parseSha256Sums(text) {
  const entries = [];
  for (const line of String(text || '').split(/\r?\n/)) {
    if (!line.trim()) continue;
    const match = /^([0-9a-f]{64}) [ *](.+)$/.exec(line);
    if (!match) {
      throw new Error(`malformed checksum line: ${line}`);
    }
    entries.push({ sha256: match[1], name: match[2] });
  }
  return entries;
}

// Parses the header of an Electron asar archive.
// Layout: UInt32 4 | UInt32 headerSize | UInt32 payloadSize | UInt32 jsonLength | JSON ...
// File data starts at 8 + headerSize; each file's "offset" is relative to that.
function parseAsarHeader(prefixBuffer) {
  if (!Buffer.isBuffer(prefixBuffer) || prefixBuffer.length < 16 || prefixBuffer.readUInt32LE(0) !== 4) {
    throw new Error('not an asar archive');
  }
  const headerSize = prefixBuffer.readUInt32LE(4);
  const jsonLength = prefixBuffer.readUInt32LE(12);
  if (16 + jsonLength > prefixBuffer.length) {
    throw new Error(`asar header needs ${16 + jsonLength} bytes, got ${prefixBuffer.length}`);
  }
  const header = JSON.parse(prefixBuffer.toString('utf8', 16, 16 + jsonLength));
  return { header, headerSize, dataOffset: 8 + headerSize };
}

function findAsarEntry(header, innerPath) {
  let node = header;
  for (const part of String(innerPath).split('/').filter(Boolean)) {
    if (!node || !node.files || !Object.prototype.hasOwnProperty.call(node.files, part)) {
      return null;
    }
    node = node.files[part];
  }
  return node && !node.files ? node : null;
}

const GIT_SHA_PATTERN = /^[0-9a-f]{40}$/;

function isGitSha(value) {
  return GIT_SHA_PATTERN.test(String(value || ''));
}

module.exports = {
  BROKEN_SIGNATURE_MARKERS,
  artifactPrefixFromPattern,
  assessFuseFlipAfterSeal,
  classifySpctlOutput,
  describeExecutableMismatch,
  detectExecutableFormat,
  expectedExecutableFormat,
  findAsarEntry,
  formatSha256Sums,
  isGitSha,
  isInstallerFileName,
  isPythonBytecodePath,
  isUpdateMetadataFileName,
  parseAsarHeader,
  parsePinnedUvVersionFromPowerShell,
  parsePinnedUvVersionFromShell,
  parseSha256Sums,
  parseUvVersionOutput,
  readPlistString,
  uvBinaryName
};
