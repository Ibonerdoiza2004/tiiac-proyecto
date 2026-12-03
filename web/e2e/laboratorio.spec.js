import { expect, test } from '@playwright/test';

// El servidor de desarrollo usa el backend simulado (VITE_API=simulado, playwright.config.js):
// estas pruebas recorren la interfaz de verdad en Chromium, con imágenes dibujadas en un
// canvas y el mismo protocolo de trabajos que la API.

test.beforeEach(async ({ page }) => {
  await page.goto('/');
});

const contador = (page, nombre) => page.locator('dt', { hasText: new RegExp(`^${nombre}$`) })
  .locator('xpath=following-sibling::dd');

test('jugar a CartPole con el teclado, revisar y guardar', async ({ page }) => {
  const selector = page.getByRole('combobox', { name: 'Entorno' });
  await page.getByRole('button', { name: 'Iniciar sesión' }).click();
  await expect(page.getByRole('status').first()).toHaveText('Esperando para empezar');
  await expect(page.getByText('Pulsa cualquier tecla para empezar la partida.')).toBeVisible();
  await expect(selector).toBeDisabled();

  const imagen = page.getByRole('img', { name: 'CartPole: última imagen de la partida' });
  await expect(imagen).toBeVisible();
  expect(await imagen.evaluate((img) => img.naturalWidth)).toBeGreaterThan(0);

  await page.keyboard.press('Space');
  await expect(page.getByRole('status').first()).toHaveText('Esperando tecla');
  await page.keyboard.down('ArrowRight');
  await expect(page.getByRole('status').first()).toHaveText('En marcha');
  await expect(contador(page, 'Partidas terminadas')).not.toHaveText('0', { timeout: 10_000 });
  // La siguiente partida espera aunque la tecla siga pulsada.
  await expect(page.getByRole('status').first()).toHaveText('Esperando para empezar');
  await page.keyboard.up('ArrowRight');

  await page.getByRole('button', { name: 'Finalizar' }).click();
  const revision = page.getByRole('form', { name: 'Revisar partidas' });
  await expect(revision).toBeVisible();
  await revision.getByRole('textbox', { name: 'Nombre del conjunto' }).fill('cartpole_e2e');
  await revision.getByRole('button', { name: 'Guardar en la biblioteca' }).click();
  await expect(page.getByText(/Guardado «cartpole_e2e»: \d+ partidas? y \d+ pares?/)).toBeVisible();
  await expect(selector).toBeEnabled();

  await selector.selectOption('mountaincar');
  await expect(page.getByText(/Guardado «cartpole_e2e»/)).toHaveCount(0);
  await expect(page.locator('.escena img')).toHaveCount(0);
  await expect(contador(page, 'Pares recogidos')).toHaveText('0');
});

test('ver al experto de Reacher, revisar y descartar', async ({ page }) => {
  await page.getByRole('combobox', { name: 'Entorno' }).selectOption('reacher');
  await expect(page.getByRole('button', { name: 'Jugar tú' })).toBeDisabled();
  const partidas = page.getByRole('spinbutton', { name: 'Partidas del experto' });
  await expect(partidas).toHaveValue('30');
  await partidas.fill('2');
  await page.getByRole('button', { name: 'Ver al experto' }).click();
  const revision = page.getByRole('form', { name: 'Revisar partidas' });
  await expect(revision).toBeVisible({ timeout: 10_000 });
  await expect(revision.getByRole('checkbox')).toHaveCount(2);
  await expect(revision.getByText('Se guardarán 2 partidas y 100 pares.')).toBeVisible();
  await revision.getByRole('button', { name: 'Descartar sesión' }).click();
  await expect(page.getByRole('button', { name: 'Ver al experto' })).toBeEnabled();
});

test('la sesión sigue al cambiar de pestaña', async ({ page }) => {
  await page.getByRole('button', { name: 'Iniciar sesión' }).click();
  await expect(page.getByRole('status').first()).toHaveText('Esperando para empezar');
  const navegacion = page.getByRole('navigation', { name: 'Navegación principal' });
  await navegacion.getByRole('button', { name: 'Comparar' }).click();
  await navegacion.getByRole('button', { name: 'Laboratorio' }).click();
  await expect(page.getByRole('button', { name: 'Finalizar' })).toBeEnabled();
});

test('ver al experto sin vista termina enseguida, sin imágenes', async ({ page }) => {
  const explorar = page.getByRole('article').filter({ has: page.getByRole('heading', { name: 'Explorar y generar' }) });
  await page.getByRole('button', { name: 'Ver agente' }).click();
  await page.getByRole('spinbutton', { name: 'Partidas del experto' }).fill('3');
  await explorar.getByRole('checkbox', { name: /Ver las partidas/ }).uncheck();
  await page.getByRole('button', { name: 'Ver al experto' }).click();
  const revision = page.getByRole('form', { name: 'Revisar partidas' });
  await expect(revision).toBeVisible({ timeout: 10_000 });
  await expect(revision.getByRole('checkbox')).toHaveCount(3);
  await expect(page.locator('.escena img')).toHaveCount(0);
});
