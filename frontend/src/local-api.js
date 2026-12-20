// Keys stay in this page's memory; they are never placed in URLs or browser storage.
const KNOWN_CONFLICT_CODES = new Set(['items_snapshot_expired', 'analysis_snapshot_expired'])

export function localApiBase(value) {
  const url = new URL(value)
  if (!['http:', 'https:'].includes(url.protocol) || !['localhost', '127.0.0.1', '[::1]'].includes(url.hostname)
    || url.username || url.password || url.search || url.hash || url.pathname !== '/') throw new Error('INVALID_LOCAL_API')
  return url.origin
}

export function createLocalApi(base, fetchImpl = fetch) {
  const baseURL = localApiBase(base)
  let token = '', generation = 0
  const controllers = new Set()
  function disconnect() {
    token = ''; generation++
    for (const controller of controllers) controller.abort()
    controllers.clear()
  }
  async function health() {
    const url = new URL('/health', baseURL)
    try {
      const response = await fetchImpl(url.href, {
        method: 'GET', signal: AbortSignal.timeout(4000),
        redirect: 'error', credentials: 'omit', cache: 'no-store',
      })
      if (!response.ok) return false
      const payload = await response.json().catch(() => null)
      return payload?.status === 'ok'
    } catch {
      return false
    }
  }
  async function request(method, path, data, options = {}, candidate = token) {
    if (!candidate) throw new Error('NOT_PAIRED')
    if (!path.startsWith('/') || path.startsWith('//')) throw new Error('INVALID_API_PATH')
    const url = new URL(path, baseURL)
    if (url.origin !== baseURL) throw new Error('INVALID_API_PATH')
    for (const [key, value] of Object.entries(options.params || {})) {
      if (value !== undefined && value !== null && value !== '') url.searchParams.set(key, String(value))
    }
    const epoch = generation, controller = new AbortController()
    controllers.add(controller)
    const signals = [controller.signal, AbortSignal.timeout(30000)]
    if (options.signal) signals.push(options.signal)
    try {
      const isFormData = typeof FormData !== 'undefined' && data instanceof FormData
      const body = (isFormData || data instanceof Blob) ? data : data === undefined ? undefined : JSON.stringify(data)
      const defaultHeaders = (body !== undefined && !isFormData) ? { 'Content-Type': 'application/json' } : {}
      const response = await fetchImpl(url.href, {
        method, body, signal: AbortSignal.any(signals), redirect: 'error', credentials: 'omit', cache: 'no-store',
        headers: { ...defaultHeaders, ...options.headers, Authorization: 'Bearer ' + candidate },
      })
      if (!response.ok) {
        if (response.status === 401 && epoch === generation) disconnect()
        const error = new Error('HTTP_' + response.status)
        // Only expose known public recovery signals, never arbitrary server text.
        if (response.status === 409) {
          const problem = await response.json().catch(() => null)
          const code = problem?.detail?.code
          if (KNOWN_CONFLICT_CODES.has(code)) error.code = code
        }
        throw error
      }
      const result = options.responseType === 'blob' ? await response.blob() : await response.json()
      if (epoch !== generation) throw new DOMException('Session changed', 'AbortError')
      return { data: result }
    } finally { controllers.delete(controller) }
  }
  return {
    disconnect,
    health,
    async pair(candidate) {
      disconnect()
      if (!/^[A-Za-z0-9_-]{43,128}$/.test(candidate)) throw new Error('INVALID_KEY')
      const response = await request('GET', '/session', undefined, {}, candidate)
      if (response.data?.role !== 'admin') throw new Error('ADMIN_KEY_REQUIRED')
      token = candidate
    },
    async exchangeDesktopBootstrap(bootstrapCode) {
      disconnect()
      if (!/^[A-Za-z0-9_-]{43,128}$/.test(bootstrapCode)) throw new Error('INVALID_BOOTSTRAP')
      const url = new URL('/desktop/exchange', baseURL)
      const response = await fetchImpl(url.href, {
        method: 'POST',
        body: JSON.stringify({ bootstrap_code: bootstrapCode }),
        headers: { 'Content-Type': 'application/json' },
        signal: AbortSignal.timeout(8000),
        redirect: 'error',
        credentials: 'omit',
        cache: 'no-store',
      })
      if (!response.ok) throw new Error('HTTP_' + response.status)
      const payload = await response.json().catch(() => null)
      if (typeof payload?.admin_token !== 'string') throw new Error('INVALID_BOOTSTRAP_RESPONSE')
      await this.pair(payload.admin_token)
    },
    get: (path, options) => request('GET', path, undefined, options),
    post: (path, data, options) => request('POST', path, data, options),
    delete: (path, options) => request('DELETE', path, undefined, options),
  }
}
