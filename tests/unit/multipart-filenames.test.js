'use strict';

// Regression test for F83: main.js uploads documents to the backend as
// multipart/form-data built with the form-data package. Up to 4.0.5 it wrote
// file names into Content-Disposition unescaped, so 'Q3 "final" report.pdf'
// was cut at the first quote (and lost its .pdf suffix) and a name with a
// line break split the header and dropped the part. This sends the same
// request main.js sends (shared axios client, FormData, getHeaders()) to a
// local server and checks every part arrives with its exact name.

const assert = require('node:assert/strict');
const http = require('node:http');
const { after, before, describe, it } = require('node:test');
const FormData = require('form-data');

const { createBackendClient } = require('../../lib/backend-connection');

const UPLOADS = [
  { name: 'Q3 "final" report.pdf', contentType: 'application/pdf', data: Buffer.from('%PDF-1.4 quoted') },
  { name: 'line\nbreak.png', contentType: 'image/png', data: Buffer.from('png with LF in its name') },
  { name: 'carriage\r\nreturn.jpg', contentType: 'image/jpeg', data: Buffer.from('jpeg with CRLF in its name') },
  { name: 'He said "hi".png', contentType: 'image/png', data: Buffer.from('png with two quotes') },
  { name: 'résumé 2026.pdf', contentType: 'application/pdf', data: Buffer.from('%PDF-1.4 accents') }
];

// The HTML multipart/form-data encoding that form-data >= 4.0.6 follows:
// '"' -> %22, CR -> %0D, LF -> %0A inside the quoted parameter.
function decodeFormDataParameter(value) {
  return value.replace(/%22/g, '"').replace(/%0D/g, '\r').replace(/%0A/g, '\n');
}

function parseMultipart(body, contentType) {
  const match = /boundary=([^;]+)/.exec(contentType);
  assert.ok(match, `no boundary in ${contentType}`);
  const delimiter = Buffer.from(`--${match[1]}`);
  const parts = [];
  let start = body.indexOf(delimiter);
  while (start !== -1) {
    const next = body.indexOf(delimiter, start + delimiter.length);
    if (next === -1) {
      break;
    }
    // Skip the CRLF after the delimiter; drop the CRLF before the next one.
    const chunk = body.subarray(start + delimiter.length + 2, next - 2);
    const headerEnd = chunk.indexOf('\r\n\r\n');
    const headerLines = chunk.subarray(0, headerEnd).toString('utf8').split('\r\n');
    parts.push({ headerLines, data: chunk.subarray(headerEnd + 4) });
    start = next;
  }
  return parts;
}

function readHeader(headerLines, name) {
  const prefix = `${name.toLowerCase()}:`;
  const line = headerLines.find((candidate) => candidate.toLowerCase().startsWith(prefix));
  return line ? line.slice(prefix.length).trim() : null;
}

describe('multipart uploads to the backend (F83)', () => {
  let server;
  let port;
  let received;

  before(async () => {
    server = http.createServer((request, response) => {
      const chunks = [];
      request.on('data', (chunk) => chunks.push(chunk));
      request.on('end', () => {
        received = { contentType: request.headers['content-type'], body: Buffer.concat(chunks) };
        response.setHeader('Content-Type', 'application/json');
        response.end('{"success":true}');
      });
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    port = server.address().port;
  });

  after(() => new Promise((resolve) => server.close(resolve)));

  it('keeps quotes and line breaks in file names intact', async () => {
    const formData = new FormData();
    for (const upload of UPLOADS) {
      formData.append('files', upload.data, { filename: upload.name, contentType: upload.contentType });
    }
    formData.append('prompt_type', 'document');

    const client = createBackendClient({ port, token: 'test-token' });
    const response = await client.post('/queue/add', formData, {
      headers: formData.getHeaders(),
      maxContentLength: Infinity,
      maxBodyLength: Infinity
    });
    assert.equal(response.data.success, true);

    const fileParts = parseMultipart(received.body, received.contentType)
      .filter((part) => /filename="/.test(readHeader(part.headerLines, 'Content-Disposition') || ''));
    // No part is dropped or split by a line break in its name.
    assert.equal(fileParts.length, UPLOADS.length);

    fileParts.forEach((part, index) => {
      const upload = UPLOADS[index];
      // Every header line is a single, well-formed line.
      assert.equal(part.headerLines.length, 2, `headers of ${JSON.stringify(upload.name)}: ${part.headerLines}`);
      const disposition = readHeader(part.headerLines, 'Content-Disposition');
      const filenameMatch = /^form-data; name="files"; filename="([^"]*)"$/.exec(disposition);
      assert.ok(filenameMatch, `unexpected Content-Disposition: ${disposition}`);
      assert.equal(decodeFormDataParameter(filenameMatch[1]), upload.name);
      assert.equal(readHeader(part.headerLines, 'Content-Type'), upload.contentType);
      assert.deepEqual(part.data, upload.data);
    });

    // The exact bytes for the quoted name: werkzeug decodes %22 back to '"'.
    const quoted = readHeader(fileParts[0].headerLines, 'Content-Disposition');
    assert.equal(quoted, 'form-data; name="files"; filename="Q3 %22final%22 report.pdf"');
  });
});
