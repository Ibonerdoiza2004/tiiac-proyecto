import { defineConfig, devices } from '@playwright/test';

// Pruebas de punta a punta contra el servidor de desarrollo de Vite con el backend simulado.
const PUERTO = 5173;

export default defineConfig({
  testDir: './e2e',
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: {
    baseURL: `http://127.0.0.1:${PUERTO}`,
    locale: 'es-ES',
    trace: 'retain-on-failure',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: {
    // Con el backend simulado: las pruebas no necesitan Python ni la biblioteca.
    command: `npm run dev -- --host 127.0.0.1 --port ${PUERTO}`,
    env: { VITE_API: 'simulado' },
    url: `http://127.0.0.1:${PUERTO}`,
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
