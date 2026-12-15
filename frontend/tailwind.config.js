/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        clinical: {
          bg: "#070b14",
          card: "#0f172a",
          border: "#1e293b",
        },
      },
    },
  },
  plugins: [],
};
