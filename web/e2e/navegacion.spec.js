import { expect, test } from '@playwright/test';

test.beforeEach(async ({ page }) => {
  await page.goto('/');
});

test('arranca en el Laboratorio con CartPole', async ({ page }) => {
  await expect(page).toHaveTitle('GAIL lab');
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Laboratorio de imitación');
  await expect(page.getByRole('combobox', { name: 'Entorno' })).toHaveValue('cartpole');
  await expect(page.getByText('CartPole-v1 · acciones discretas')).toBeVisible();
});

test('cambia de pestaña y conserva el entorno elegido', async ({ page }) => {
  const navegacion = page.getByRole('navigation', { name: 'Navegación principal' });
  await page.getByRole('combobox', { name: 'Entorno' }).selectOption('reacher');

  for (const [pestana, titulo] of [
    ['Comparar', 'Compara lo que han aprendido.'],
    ['Biblioteca', 'Cada experimento, en su sitio.'],
    ['Laboratorio', 'Laboratorio de imitación'],
  ]) {
    await navegacion.getByRole('button', { name: pestana }).click();
    await expect(navegacion.getByRole('button', { name: pestana })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(page.getByRole('heading', { level: 1 })).toHaveText(titulo);
    await expect(page.getByText('Reacher-v5 · acciones continuas')).toBeVisible();
  }
});

// Acrobot dibuja imágenes cuadradas (500 × 500) y la vista es 3:2; el simulado siempre las da
// de 600 × 400, así que la vista se prueba aquí con imágenes de otras proporciones. Antes la
// imagen ocupaba todo el ancho y se recortaba por abajo.
for (const [nombre, ancho, alto] of [['cuadrada', 500, 500], ['alta', 300, 600],
  ['ancha', 900, 300], ['3:2', 600, 400]]) {
  test(`la vista enseña entera una imagen ${nombre}`, async ({ page }) => {
    const medidas = await page.evaluate(async ([w, h]) => {
      const lienzo = document.createElement('canvas');
      lienzo.width = w;
      lienzo.height = h;
      const escena = document.createElement('div');
      escena.className = 'escena';
      escena.innerHTML = '<span class="escena-etiqueta">Vista del entorno</span>';
      const imagen = document.createElement('img');
      imagen.src = lienzo.toDataURL();
      escena.append(imagen);
      document.querySelector('main').prepend(escena);
      await imagen.decode();
      const caja = escena.getBoundingClientRect();
      const img = imagen.getBoundingClientRect();
      const encima = document.elementFromPoint(caja.left + 12, caja.top + 12);
      return { caja: [caja.width, caja.height], img: [img.width, img.height],
        etiquetaVisible: encima?.classList.contains('escena-etiqueta') };
    }, [ancho, alto]);
    expect(medidas.img[0]).toBeLessThanOrEqual(medidas.caja[0]);
    expect(medidas.img[1]).toBeLessThanOrEqual(medidas.caja[1]);
    expect(medidas.etiquetaVisible).toBe(true);
  });
}

test('en un móvil no hay desplazamiento horizontal', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  const sobra = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(sobra).toBeLessThanOrEqual(0);
});
