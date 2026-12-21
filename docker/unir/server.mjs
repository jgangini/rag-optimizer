import { createServer, request } from 'node:http';
import { randomBytes, scrypt, timingSafeEqual } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import { promisify } from 'node:util';

const derive = (password, salt) => promisify(scrypt)(password, salt, 32,
  { N: 131072, r: 8, p: 1, maxmem: 160 * 1024 * 1024 });
const origin = 'https://unir.cloudtechnext.net';
const cookie = '__Host-unir';
const ttl = 7200;
const read = path => readFileSync(new URL(path, import.meta.url));

export async function verifier(password) {
  if (!password || password.length > 256) throw new Error('Invalid password length');
  const salt = randomBytes(16).toString('hex');
  return { salt, hash: (await derive(password, salt)).toString('hex') };
}

export function portal({salt, hash}, clock = Date.now, backend = 'http://api:8000') {
  const expected = Buffer.from(hash, 'hex');
  if (expected.length !== 32 || !salt) throw new Error('Missing verifier');
  const form = read('login.html').toString();
  const chat = process.env.LANDING_CHAT ? '/chat?conversation_id=' + encodeURIComponent(process.env.LANDING_CHAT) : '/home';
  const html = read('site/index.html');
  const assets = new Map();
  const mime = { js: 'text/javascript', css: 'text/css', zip: 'application/zip', jsonl: 'application/x-ndjson', svg: 'image/svg+xml', woff2: 'font/woff2' };
  for (const dir of ['', 'assets/']) {
    for (const name of readdirSync(new URL('site/' + dir, import.meta.url))) {
      const type = mime[name.split('.').pop()];
      if (type && Object.hasOwn(mime, name.split('.').pop())) assets.set('/' + dir + name, [type, read('site/' + dir + name)]);
    }
  }
  const sessions = new Map();
  let failures = [], busy = false;
  return createServer({ requestTimeout: 300000, headersTimeout: 10000 }, async (req, res) => {
    const now = clock();
    for (const [sid, expiry] of sessions) if (expiry <= now) sessions.delete(sid);
    const sid = req.headers.cookie?.match(/(?:^|;\s*)__Host-unir=([a-f0-9]{64})(?:;|$)/)?.[1];
    const path = req.url;
    res.setHeader('Cache-Control', 'private, no-store');
    res.setHeader('Content-Type', 'text/html; charset=utf-8');
    res.setHeader('Content-Security-Policy', "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'");
    const reply = (code, body = '') => { res.writeHead(code); res.end(body); };
    const redirect = url => { res.setHeader('Location', url); reply(303); };
    const error = (code, message) => reply(code, form.replace('<!--error-->', '<p role="alert">' + message + '</p>'));
    const setSession = token => res.setHeader('Set-Cookie',
      cookie + '=' + token + '; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=' + (token ? ttl : 0));

    const route = path.split('?')[0];
    if (route.startsWith('/api/')) {
      if (!sessions.has(sid)) return reply(401);
      if (!['GET', 'HEAD', 'POST', 'PUT', 'DELETE'].includes(req.method)) return reply(405);
      if (!['GET', 'HEAD'].includes(req.method) && req.headers.origin !== origin) return reply(403);
      // Server filesystem paths are a CLI-only facility. The UI uploads ZIPs instead.
      if (/[%\\]|\/\.\.?\//.test(route) || (req.method === 'POST' && route.replace(/\/+$/, '') === '/api/projects')) return reply(403);
      const headers = {};
      for (const key of ['content-type', 'content-length', 'accept']) {
        if (req.headers[key]) headers[key] = req.headers[key];
      }
      const upstream = request(backend, { path, method: req.method, headers }, response => {
        for (const key of ['content-type', 'content-disposition']) {
          if (response.headers[key]) res.setHeader(key, response.headers[key]);
        }
        res.writeHead(response.statusCode);
        response.on('error', () => res.destroy());
        response.pipe(res);
      });
      upstream.setTimeout(600000, () => upstream.destroy());
      upstream.on('error', () => res.headersSent ? res.destroy() : reply(502));
      res.on('close', () => upstream.destroy());
      req.pipe(upstream);
      return;
    }
    if (req.method === 'POST') {
      if (req.headers.origin !== origin) return reply(403);
      if (path === '/logout') {
        sessions.delete(sid);
        setSession('');
        return redirect('/login');
      }
      if (path !== '/login') return reply(404);
      if (req.headers['content-type']?.split(';')[0] !== 'application/x-www-form-urlencoded') return reply(415);
      if (!(Number(req.headers['content-length']) <= 4096)) return reply(413);
      failures = failures.filter(t => t > now - 60000);
      if (busy || failures.length >= 10) {
        res.setHeader('Retry-After', '60');
        return error(429, 'Espera un momento antes de volver a intentarlo.');
      }
      let body = '';
      try {
        req.setEncoding('utf8');
        for await (const chunk of req) body += chunk;
      } catch { return reply(400); }
      if (busy || failures.length >= 10) return reply(429);
      const fields = new URLSearchParams(body);
      busy = true;
      try {
        const derived = await derive(fields.get('password') || '', salt);
        if (!timingSafeEqual(derived, expected) || fields.get('username') !== 'unir') {
          failures.push(now);
          return error(403, 'Usuario o contraseña incorrectos. Vuelve a intentarlo.');
        }
        sessions.delete(sid);
        if (sessions.size >= 512) sessions.delete(sessions.keys().next().value);
        const token = randomBytes(32).toString('hex');
        sessions.set(token, now + ttl * 1000);
        setSession(token);
        return redirect(chat);
      } catch { return reply(503); }
      finally { busy = false; }
    }
    if (!['GET', 'HEAD'].includes(req.method)) return reply(405);
    if (!sessions.has(sid)) {
      if (path === '/login') return reply(200, form);
      // Dokploy probes the private upstream directly and expects an unauthenticated response.
      if (path === '/' && req.headers.host === '127.0.0.1:8080') return reply(401, form);
      if (['/', '/chat', '/home', '/settings', '/calibration', '/corpus', '/projects'].includes(route)) return redirect('/login');
      return reply(401);
    }
    if (['/', '/login'].includes(route)) return redirect(chat);
    if (['/chat', '/home', '/settings', '/calibration', '/corpus', '/projects'].includes(route)
        || route.startsWith('/calibration/experiments/')) return reply(200, html);
    if (!assets.has(path)) return reply(404);
    const [type, bytes] = assets.get(path);
    res.setHeader('Content-Type', type + '; charset=utf-8');
    reply(200, bytes);
  });
}

if (import.meta.main) {
  if (process.argv[2] === 'hash') {
    let password = '';
    for await (const chunk of process.stdin) password += chunk;
    process.stdout.write(JSON.stringify(await verifier(password.replace(/\r?\n$/, ''))));
  } else {
    portal(JSON.parse(read('verifier.json'))).listen(8081, '0.0.0.0');
  }
}
