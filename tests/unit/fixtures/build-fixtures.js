// Synthetic binaries and archives for the build-tooling unit tests.

function machO(cpuType) {
  const buffer = Buffer.alloc(64);
  buffer.writeUInt32LE(0xfeedfacf, 0);
  buffer.writeUInt32LE(cpuType, 4);
  return buffer;
}

function elf(machine, bigEndian = false) {
  const buffer = Buffer.alloc(64);
  buffer.writeUInt32BE(0x7f454c46, 0);
  buffer[4] = 2;
  buffer[5] = bigEndian ? 2 : 1;
  if (bigEndian) buffer.writeUInt16BE(machine, 18);
  else buffer.writeUInt16LE(machine, 18);
  return buffer;
}

function pe(machine) {
  const buffer = Buffer.alloc(256);
  buffer[0] = 0x4d;
  buffer[1] = 0x5a;
  buffer.writeUInt32LE(0x80, 0x3c);
  buffer.writeUInt32BE(0x50450000, 0x80);
  buffer.writeUInt16LE(machine, 0x84);
  return buffer;
}

const CPU = { MACHO_ARM64: 0x0100000c, MACHO_X64: 0x01000007, ELF_X64: 0x3e, ELF_ARM64: 0xb7, PE_X64: 0x8664, PE_ARM64: 0xaa64 };

// Builds an asar archive the way @electron/asar lays it out: a size pickle, a
// header pickle holding the JSON index, then the file data.
function buildAsar(files) {
  const header = { files: {} };
  const chunks = [];
  let offset = 0;
  for (const [name, content] of Object.entries(files)) {
    const parts = name.split('/');
    let node = header;
    for (const part of parts.slice(0, -1)) {
      node.files[part] = node.files[part] || { files: {} };
      node = node.files[part];
    }
    const data = Buffer.from(content);
    node.files[parts[parts.length - 1]] = { size: data.length, offset: String(offset) };
    chunks.push(data);
    offset += data.length;
  }
  const json = Buffer.from(JSON.stringify(header));
  const padded = Buffer.alloc(Math.ceil(json.length / 4) * 4);
  json.copy(padded);
  const headerPickle = Buffer.alloc(8 + padded.length);
  headerPickle.writeUInt32LE(4 + padded.length, 0);
  headerPickle.writeUInt32LE(json.length, 4);
  padded.copy(headerPickle, 8);
  const sizePickle = Buffer.alloc(8);
  sizePickle.writeUInt32LE(4, 0);
  sizePickle.writeUInt32LE(headerPickle.length, 4);
  return Buffer.concat([sizePickle, headerPickle, ...chunks]);
}

module.exports = { CPU, buildAsar, elf, machO, pe };
