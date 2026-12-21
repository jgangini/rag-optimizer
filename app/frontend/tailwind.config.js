/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        primary: '#1E40AF',
        secondary: '#3B82F6',
        accent: '#D97706',
        canvas: '#F8FAFC',
        ink: '#172554',
        muted: '#E9EEF6',
        line: '#DBEAFE',
        danger: '#DC2626',
      },
      fontFamily: {
        sans: ['Fira Sans', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['Fira Code', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      boxShadow: {
        panel: '0 4px 16px rgba(30, 64, 175, 0.08)',
      },
    },
  },
  plugins: [],
};
