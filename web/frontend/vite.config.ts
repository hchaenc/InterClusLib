import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development the API runs on :8000 (uvicorn); /api requests are forwarded to it.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': process.env.ICL_API ?? 'http://127.0.0.1:8000' },
  },
})
