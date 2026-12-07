import { expect, test } from '@playwright/test';

// Con el backend simulado (VITE_API=simulado): las curvas son inventadas, pero los
// hiperparámetros son los de configs/ y el recorrido de la interfaz y el protocolo de
// trabajos son los reales.

test.beforeEach(async ({ page }) => {
  await page.goto('/');
});

const panel = (page, titulo) => page.getByRole('article').filter({
  has: page.getByRole('heading', { name: titulo }) });

test('entrenar BC con lo grabado jugando, pausar, reanudar y finalizar', async ({ page }) => {
  const explorar = panel(page, 'Explorar y generar');
  const imitar = panel(page, 'Entrenar e imitar');

  await explorar.getByRole('button', { name: 'Iniciar sesión' }).click();
  await page.keyboard.down('ArrowRight');
  await expect(explorar.locator('dt', { hasText: /^Partidas terminadas$/ })
    .locator('xpath=following-sibling::dd')).not.toHaveText('0', { timeout: 10_000 });
  await page.keyboard.up('ArrowRight');
  await explorar.getByRole('button', { name: 'Finalizar' }).click();
  await explorar.getByRole('textbox', { name: 'Nombre del conjunto' }).fill('mis_partidas');
  await explorar.getByRole('button', { name: 'Guardar en la biblioteca' }).click();
  await expect(explorar.getByText(/Guardado «mis_partidas»/)).toBeVisible();

  await imitar.getByRole('button', { name: 'BC', exact: true }).click();
  await imitar.getByRole('button', { name: 'Actualizar lista' }).click();
  await imitar.getByRole('checkbox', { name: /mis_partidas/ }).check();
  await expect(imitar.getByText(/jugadas a mano/)).toBeVisible();
  // ×2 en la velocidad de aprendizaje: de 0,001 a 0,002.
  await imitar.getByRole('button', { name: 'Doble de Velocidad de aprendizaje' }).click();
  await expect(imitar.getByLabel('Velocidad de aprendizaje', { exact: true })).toHaveValue('0,002');
  await expect(imitar.getByText('1 valor cambiado respecto al perfil')).toBeVisible();
  await imitar.getByRole('button', { name: 'Entrenar BC' }).click();

  // Entrenar no bloquea el entorno: el entrenamiento sigue en el servidor.
  const selector = page.getByRole('combobox', { name: 'Entorno' });
  await expect(selector).toBeEnabled();
  await expect(imitar.getByRole('img', { name: /Pérdida en train/ })).toBeVisible();
  await imitar.getByRole('button', { name: 'Pausar' }).click();
  await expect(imitar.getByRole('status')).toHaveText('Pausado');
  await imitar.getByRole('button', { name: 'Reanudar' }).click();
  await expect(imitar.getByRole('status')).toHaveText('Entrenando');
  await imitar.getByRole('button', { name: 'Finalizar' }).click();
  await expect(imitar.getByText(/Modelo guardado en la biblioteca: «BC · CartPole · [^»]+» \(incompleto/)).toBeVisible();
  await expect(selector).toBeEnabled();
});

test('entrenar el experto con la vista encendida y apagarla en marcha', async ({ page }) => {
  await page.getByRole('combobox', { name: 'Entorno' }).selectOption('mountaincar');
  const explorar = panel(page, 'Explorar y generar');
  await explorar.getByRole('button', { name: 'Entrenar experto' }).click();
  await expect(explorar.getByLabel('Puntuación objetivo')).toHaveValue('-90');
  await explorar.getByRole('checkbox', { name: /Ver las partidas mientras entrena/ }).check();
  await explorar.getByRole('button', { name: 'Entrenar Experto (TRPO)' }).click();

  const imagen = explorar.getByRole('img', { name: 'MountainCar: última imagen de la partida' });
  await expect(imagen).toBeVisible();
  expect(await imagen.evaluate((img) => img.naturalWidth)).toBeGreaterThan(0);
  await explorar.getByRole('checkbox', { name: 'Ver las partidas del entrenamiento' }).uncheck();
  await expect(imagen).toHaveCount(0);
  await expect(explorar.getByText(/Modelo guardado en la biblioteca: «Experto · MountainCar/))
    .toBeVisible({ timeout: 15_000 });
});

test('no deja entrenar sin datos ni con valores que no valen', async ({ page }) => {
  const imitar = panel(page, 'Entrenar e imitar');
  await imitar.getByLabel('Iteraciones', { exact: true }).fill('0');
  await imitar.getByRole('button', { name: 'Entrenar GAIL' }).click();
  await expect(imitar.getByText('Elige al menos un conjunto de demostraciones.')).toBeVisible();
  await expect(imitar.getByText('Tiene que ser como mínimo 1.')).toBeVisible();
  await expect(imitar.getByRole('progressbar')).toHaveCount(0);
});

test('BC con el conjunto congelado y 3 partidas de train, cancelando con confirmación', async ({ page }) => {
  const imitar = panel(page, 'Entrenar e imitar');
  await imitar.getByRole('button', { name: 'BC', exact: true }).click();
  await imitar.getByRole('checkbox', { name: /experto congelado/ }).check();
  await expect(imitar.getByText(/Este conjunto tiene 10 de train/)).toBeVisible();
  await imitar.getByLabel('Partidas de train').fill('3');
  await imitar.getByText('Partidas de train en su orden, con su puntuación').click();
  await expect(imitar.getByText(/se usa/)).toHaveCount(3);
  await imitar.getByRole('button', { name: 'Entrenar BC' }).click();
  await expect(imitar.getByRole('status')).toHaveText('Entrenando');
  await imitar.getByRole('button', { name: 'Cancelar' }).click();
  await expect(imitar.getByText(/no se puede deshacer/)).toBeVisible();
  await imitar.getByRole('button', { name: 'Sí, cancelar' }).click();
  await expect(imitar.getByRole('status')).toHaveText('Cancelado');
  await expect(imitar.getByText('Entrenamiento cancelado: no se ha guardado nada.')).toBeVisible();
});

test('cambiar de entorno con un entrenamiento en marcha y volver a verlo', async ({ page }) => {
  const imitar = panel(page, 'Entrenar e imitar');
  const selector = page.getByRole('combobox', { name: 'Entorno' });
  await imitar.getByRole('checkbox', { name: /experto congelado/ }).check();
  await imitar.getByRole('button', { name: 'Entrenar GAIL' }).click();
  await expect(imitar.getByRole('status')).toHaveText('Entrenando');
  await imitar.getByRole('button', { name: 'Pausar' }).click();
  await expect(imitar.getByRole('status')).toHaveText('Pausado');

  await selector.selectOption('mountaincar');
  await expect(imitar.getByText('Entrenamientos en marcha')).toHaveCount(0);
  await selector.selectOption('cartpole');
  const enMarcha = imitar.locator('.cortados').filter({ hasText: 'Entrenamientos en marcha' });
  await expect(enMarcha.getByText(/GAIL · en pausa/)).toBeVisible();
  await enMarcha.getByRole('button', { name: 'Ver' }).click();
  await expect(imitar.getByRole('status')).toHaveText('Pausado');
  await imitar.getByRole('button', { name: 'Reanudar' }).click();
  await imitar.getByRole('button', { name: 'Finalizar' }).click();
  await expect(imitar.getByText(/Modelo guardado en la biblioteca: «GAIL · CartPole/)).toBeVisible();
});
