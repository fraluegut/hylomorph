# Guía de captura en campo: saber dónde faltan fotos

Ideas recogidas el 2026-12-06 para seguir. Nada implementado todavía.

## Objetivo

Mientras se fotografía una pieza o una pared, saber en el momento:

- qué zonas ya tienen fotos suficientes para una **calidad X**,
- dónde faltan fotos y hay que repetir,
- si la última foto **ha servido o no** (y por qué).

Flujo de trabajo: primero de lejos (toda la pared o pieza), luego acercándose
por pasos. Visualización con una **escala de color** (ramp).

La cámara de trabajo es una **Nikon Z6**, no el móvil: las fotos que se
procesan son las de la Z6. El móvil o una pantalla solo sirven para ver la guía.
Todo el procesado (alineación, densa, malla, textura, Drawing Studio) se queda
en Hylomorph.

## Métrica de calidad

Calidad = resolución sobre la superficie en **mm/píxel (GSD)**, no número de fotos.

```
GSD_efectivo = distancia / focal_px / cos(ángulo de incidencia)
```

Un trozo de superficie está cubierto a calidad X si:

- lo ven ≥ 3 fotos con GSD ≤ X,
- ángulo de incidencia < ~60°,
- al menos dos fotos con rayos separados ≥ ~10° (si no, la profundidad es mala),
- las fotos son nítidas (varianza del Laplaciano).

Valores orientativos de X: 5 mm/px para el levantamiento general, 1 mm/px para
piedra a piedra, 0,3 mm/px para marcas de cantero o grafitos.

Escala de color:

| Color    | Significado                                                |
|----------|------------------------------------------------------------|
| gris     | no visto                                                   |
| rojo     | 1 foto                                                     |
| naranja  | ≥ 2 fotos, pero GSD > 2X                                   |
| amarillo | GSD entre X y 2X, o geometría pobre (rayos casi paralelos) |
| verde    | cumple X                                                   |

Informe por zona, por ejemplo: "pared norte: 78 % a 1 mm".

## Opción elegida: Z6 conectada a Hylomorph

```
Z6 ──USB/Wi-Fi──> (Raspberry Pi) ──Wi-Fi──> portátil con Hylomorph
                        ▲                          │
                        └── pantalla: mapa de color ┘
```

1. Se dispara normal. La foto sale de la cámara al momento.
2. Comprobaciones rápidas (< 1 s): nitidez, exposición (quemados/empastados),
   solape con la foto anterior.
3. Se envía solo el JPEG (disparar RAW + JPEG; el RAW queda en la tarjeta).
4. Hylomorph **registra** la foto contra la alineación ya hecha (PnP contra la
   nube dispersa, segundos, sin rehacer la alineación) y actualiza el mapa de
   cobertura.
5. Veredicto en pantalla:
   - "Ha servido": encaja, la zona sube de color.
   - "No ha servido": no encaja, borrosa o no aporta nada nuevo.

Encaje con el flujo de lejos a cerca:

- Primera pasada de lejos (10–30 fotos): Hylomorph la alinea en minutos. Es el
  mapa base.
- Después cada foto cercana se coloca contra ese mapa.
- Cuidado con saltar de escala de golpe (10 m → 50 cm): la foto puede no
  encajar. Acercarse por pasos (10 m, 4 m, 1,5 m…). Si falta un paso, el
  sistema lo dice ("no encaja").

### Montajes posibles (de más simple a más portátil)

- **A. Sin hardware nuevo (para probar ya).** Wi-Fi de la Z6 → Nikon Wireless
  Transmitter Utility en el PC con envío automático a una carpeta → Hylomorph
  vigila la carpeta → el navegador del móvil hace de pantalla. Lento (segundos
  por foto) y poco alcance, pero valida la idea.
  Menú de la cámara: Configuración > Conectar a PC > Ajustes de red.
- **B. Cable USB al portátil en la mochila.** Rápido, toda la GPU disponible.
- **C. Raspberry Pi en la cámara.** Pi 5 + cable USB-C + powerbank + pantalla
  pequeña opcional en la zapata. La Pi recibe con
  `gphoto2 --wait-event-and-download` (hay que confirmar que funciona con la
  Z6), comprueba nitidez y reenvía al portátil. Lo pesado sigue en el portátil.

## Plan en Hylomorph

1. **Mapa de cobertura.** Colorear el modelo (malla o nube) por mm/px frente a
   la calidad X, con número de vistas, ángulo y nitidez. Sirve también para
   revisar una toma al volver del campo. Base existente: `core/accuracy.py`
   (resolución y solape).
2. **Modo en vivo.** Vigilar una carpeta, registrar cada foto nueva contra la
   alineación existente, actualizar el mapa y servir una página web (para el
   móvil o la pantalla de la Pi) con el mapa y el veredicto de la última foto.
3. **Raspberry Pi.** Script con gphoto2 + nitidez que reenvía a esa carpeta.
   Al final: A y B ya funcionan sin Pi.

Siguiente paso propuesto: hacer 1 y 2 y probar con el montaje A.

## Alternativas estudiadas y descartadas (por ahora)

### App móvil propia

- **Modo 3D con ARCore:** pose de cada foto + Depth API (profundidad desde el
  movimiento, sin sensor) → malla burda de 2–3 cm → cobertura en tiempo real
  sobre la cámara. Offline, ligera (malla de pocos MB). Límites: deriva de unos
  cm, profundidad fiable hasta ~5–8 m, superficies lisas o brillantes flojas.
- **Modo plano (cualquier Android):** foto general de la pared como "mapa";
  cada foto cercana se empareja con ella (ORB/AKAZE + homografía) → dónde cae y
  su GSD relativa. Escala absoluta con una medida conocida, un jalón o las
  dianas codificadas (`coded_targets.py`). Solo vale para planos.
- Descartada porque la idea es fotografiar con la Z6, no con el móvil.

### Apps existentes

- **RealityScan Mobile** (Epic, gratis, Android con ARCore): pinta la cobertura
  en verde/naranja/rojo y desde la 1.8 tiene guía AR en vivo. Pensada para
  objetos y su nube; sin calidad X en mm/px. Útil como referencia de interfaz.
  Pendiente comprobar si exporta las fotos originales.
- **PIX4Dcatch:** malla AR de cobertura en vivo, RTK; de pago, mejor en iPhone LiDAR.
- **Polycam:** solo cuenta fotos.
- Ninguna combina calidad X en mm/px + flujo de lejos a cerca + paredes /
  arqueología + exportación a software propio sin nube. Ese es el hueco.

### Sensores de profundidad baratos

- **VL53L9CX (ST)** del proyecto USB-LiDAR del tuit: ~55–65 $ el módulo solo,
  54×42 puntos (muy poca resolución), y mucho trabajo de integración en Android.
  No hace falta para guiar la toma.
- Si algún día hace falta profundidad por hardware: móvil de segunda mano con
  ToF (Galaxy Note10+ / S20 Ultra), que ARCore usa sin programar nada.

### Investigación de referencia

- Purdue, ISMAR 2019: guía AR para adquisición 3D (vistas que faltan, solape y
  distancia constantes).
  https://www.cs.purdue.edu/cgvlab/papers/popescu/popescuARGuidance3DAcquisition_ISMAR2019.pdf
- Ummerle y Friedrich 2025: asistente XR con cobertura en tiempo real.
  https://scitepress.org/Papers/2025/132598/132598.pdf
- ISARC 2020: guía de "mejor siguiente vista" con smartphone.
  https://www.iaarc.org/publications/fulltext/ISARC_2020_Paper_334.pdf
- FRUCT: recomendaciones al operador con móvil (Next Best View).
  https://fruct.org/publications/volume-32/fruct32/files/Zas.pdf
