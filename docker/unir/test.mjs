import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'node:http';
import { portal, verifier } from './server.mjs';

test('Acceso del tribunal, aislamiento y caducidad', async t => {
  let now = 0;
  const api = createServer((req, res) => {
    assert.equal(req.headers.cookie, undefined);
    assert.equal(req.headers.authorization, undefined);
    res.end(req.method + ' ' + req.url);
  });
  await new Promise(resolve => api.listen(0, '127.0.0.1', resolve));
  t.after(() => api.close());
  const server = portal(await verifier('only-for-local-tests'), () => now, 'http://127.0.0.1:' + api.address().port);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const base = 'http://127.0.0.1:' + server.address().port;
  const origin = 'https://unir.cloudtechnext.net';
  async function request(path, status, cookie = '', body, from = origin) {
    const response = await fetch(base + path, { redirect: 'manual', headers: { origin: from, cookie },
      method: body ? 'POST' : 'GET', body });
    assert.equal(response.status, status, path);
    assert.equal(response.headers.get('www-authenticate'), null);
    assert.match(response.headers.get('cache-control'), /no-store/);
    return response;
  }
  const login = new URLSearchParams({username:'unir', password:'only-for-local-tests'});
  assert.equal((await request('/', 303)).headers.get('location'), '/login');
  assert.match(await (await request('/login', 200)).text(), /type="password"/);
  await request('/api/health', 401);
  await request('/login', 403, '', login, 'https://invalid.example');
  await request('/login', 403, '', new URLSearchParams({ username:'unir', password:'wrong' }));
  const auth = await request('/login', 303, '', login);
  const header = auth.headers.get('set-cookie');
  assert.match(header, /Secure; HttpOnly; SameSite=Lax/);
  const cookie = header.split(';')[0];
  const path = auth.headers.get('location');
  const html = await (await request(path, 200, cookie)).text();
  const asset = html.match(/src="([^"]+)"/)[1];
  await request(asset, 401);
  await request(asset, 200, cookie);
  for (const page of ['/home', '/settings', '/chat?new=1', '/calibration']) {
    assert.equal(await (await request(page, 200, cookie)).text(), html);
  }
  await request('/verifier.json', 404, cookie);
  await request('/api/projects', 403, cookie, login);
  await request('/api/projects/import', 403, cookie, login, 'https://invalid.example');
  await request('/api/settings/providers', 401);
  assert.equal(await (await request('/api/health', 200, cookie)).text(), 'GET /api/health');
  assert.equal(await (await request('/api/projects/import?name=Prueba', 200, cookie, login)).text(), 'POST /api/projects/import?name=Prueba');
  await request('/logout', 403, cookie, login, 'https://invalid.example');
  await request('/logout', 303, cookie, login);
  await request('/home', 303, cookie);
  const next = (await request('/login', 303, '', login)).headers.get('set-cookie').split(';')[0];
  assert.notEqual(next, cookie);
  now += 7200000;
  await request('/api/health', 401, next);
});
