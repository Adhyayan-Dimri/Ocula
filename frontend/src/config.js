const sanitizeBaseUrl = (val) => {
  let clean = (val || 'http://localhost:8000').trim().replace(/^['"]|['"]$/g, '').replace(/\/+$/, '');
  if (!/^https?:\/\//i.test(clean)) {
    const scheme = /^(localhost|127\.0\.0\.1)/i.test(clean) ? 'http://' : 'https://';
    clean = `${scheme}${clean}`;
  }
  return clean;
};

const rawApiUrl = sanitizeBaseUrl(import.meta.env.VITE_API_URL);

export const API_BASE_URL = rawApiUrl;
export const WS_BASE_URL = rawApiUrl.replace(/^https:\/\//i, 'wss://').replace(/^http:\/\//i, 'ws://');

export function resolveMediaUrl(pathOrUrl) {
  if (!pathOrUrl) return '';
  if (pathOrUrl.startsWith('blob:') || pathOrUrl.startsWith('data:')) {
    return pathOrUrl;
  }
  if (/^https?:\/\/localhost:8000/i.test(pathOrUrl)) {
    return pathOrUrl.replace(/^https?:\/\/localhost:8000/i, API_BASE_URL);
  }
  if (/^https?:\/\//i.test(pathOrUrl)) {
    return pathOrUrl;
  }
  // Only route backend API / WebSocket paths to API_BASE_URL; keep static public assets like /demo_surveillance.mp4 local
  if (pathOrUrl.startsWith('/api/') || pathOrUrl.startsWith('/ws/')) {
    return `${API_BASE_URL}${pathOrUrl}`;
  }
  return pathOrUrl.startsWith('/') ? pathOrUrl : `/${pathOrUrl}`;
}
