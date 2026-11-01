/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        brand: {
          dark: '#0f172a',    // Deep slate navy
          header: '#1e293b',
          teal: '#0ea5e9',    // Technical blue/teal accent
          tealDark: '#0284c7',
          lightBg: '#f8fafc',
          border: '#e2e8f0',
          danger: '#ef4444',
          warning: '#f59e0b',
          success: '#10b981'
        }
      }
    },
  },
  plugins: [],
}
