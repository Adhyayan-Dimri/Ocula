const rawApiUrl = (import.meta.env.VITE_API_URL || 'http://localhost:8000').trim().replace(/\/+$/, '');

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
  return `${API_BASE_URL}${pathOrUrl.startsWith('/') ? '' : '/'}${pathOrUrl}`;
}
