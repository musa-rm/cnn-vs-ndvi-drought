// ===========================================================================
// s01_export.js  --  paste into the Earth Engine Code Editor
//                    https://code.earthengine.google.com
//
// Press Run, then open the Tasks tab on the right and click Run on each of
// the seven tasks. They land in a "drought" folder in your Google Drive.
// Download them into this project's data\ subfolder, then run s02 in MATLAB.
//
// Registration: create a Cloud project on your PERSONAL account and register
// it for NONCOMMERCIAL use as individual research. The Community Tier needs
// no institutional affiliation. Do not register it as REA work -- government
// operational use is billed.
//
// Quota note: VCI is NOT computed here. Each export builds exactly one
// seasonal composite, so the seven tasks together cost seven composites
// rather than forty-nine. MATLAB computes VCI from the exported NDVI bands,
// where it is free.
// ===========================================================================

var AOI = ee.Geometry.Rectangle([7.0, 11.0, 10.6, 13.2]);  // Katsina/Kano/Jigawa
var YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025];
var SCALE = 80;
var CRS = 'EPSG:32632';
var DROUGHT_Z = -0.5;
var BANDS = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'];

Map.centerObject(AOI, 7);
Map.addLayer(AOI, {color: 'red'}, 'study area');

// --- cropland mask: ESA WorldCover, class 40 ------------------------------
var crop = ee.ImageCollection('ESA/WorldCover/v200').first()
             .select('Map').eq(40).rename('cropland');

// --- peak-season Sentinel-2 composite -------------------------------------
// Cloud Score+ rather than QA60; it handles Sahelian dust and haze far better,
// which matters during and just after the rains.
function s2Peak(year) {
  var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
             .filterBounds(AOI)
             .filterDate(year + '-08-01', year + '-09-15');
  var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');

  return s2.linkCollection(cs, ['cs'])
           .map(function (img) {
             return img.updateMask(img.select('cs').gte(0.6));
           })
           .select(BANDS)
           .median()
           .divide(10000)
           .clip(AOI);
}

// --- rainfall anomaly: CHIRPS, Jun-Sep, vs 1991-2020 ----------------------
// Gaussian z-score, not a gamma-fitted SPI. Over 30 years of seasonal totals
// the difference is minor, but state it in the methods.
var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation');

function seasonTotal(y) {
  y = ee.Number(y);
  return chirps.filterDate(ee.Date.fromYMD(y, 6, 1),
                           ee.Date.fromYMD(y, 9, 30)).sum();
}

var clim = ee.ImageCollection.fromImages(
  ee.List.sequence(1991, 2020).map(seasonTotal));
var climMean = clim.mean();
var climStd = clim.reduce(ee.Reducer.stdDev());

function rainfallZ(year) {
  return seasonTotal(year).subtract(climMean)
           .divide(climStd.max(1e-6)).rename('z');
}

// --- assemble and queue ---------------------------------------------------
YEARS.forEach(function (year) {
  var s2 = s2Peak(year);
  var ndvi = s2.normalizedDifference(['B8', 'B4']).rename('ndvi');

  var z = rainfallZ(year);
  var label = z.lt(DROUGHT_Z).rename('label');

  var stack = s2.addBands(ndvi).multiply(10000)
                .addBands(z.multiply(100).rename('z'))
                .addBands(label)
                .addBands(crop)
                .toInt16()
                .updateMask(crop)
                .unmask(0)
                .clip(AOI);

  Export.image.toDrive({
    image: stack,
    description: 'drought_' + year,
    folder: 'drought',
    fileNamePrefix: 'drought_' + year,
    region: AOI,
    scale: SCALE,
    crs: CRS,
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });
});

print('Seven tasks queued. Open the Tasks tab and run each one.');
print('Bands: 1 B2, 2 B3, 3 B4, 4 B8, 5 B11, 6 B12, 7 ndvi, 8 z, 9 label, 10 cropland');
print('VCI is computed later, in MATLAB, from the ndvi bands.');
