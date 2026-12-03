% =========================================================================
% s02_make_tiles.m
% Two passes over the exported GeoTIFFs:
%   pass 1  builds the NDVI climatology (per-pixel min and max across years)
%           that VCI needs. Doing this here rather than in Earth Engine saves
%           roughly seven times the cloud compute.
%   pass 2  cuts 64x64 tiles, filters them, and records for each tile:
%             - the 6-band reflectance stack      (CNN input)
%             - mean NDVI and mean VCI            (baseline features)
%             - mean rainfall anomaly z           (REGRESSION target)
%             - the binary drought label          (kept for reference)
%
% Then it prints the distribution of z by year. Read that before training.
%
% Put the seven drought_YYYY.tif files in the data\ subfolder first.
% =========================================================================

clear; clc;

DATADIR  = 'data';
YEARS    = 2019:2025;
TILE     = 64;            % 64 px at 80 m = 5.12 km, one CHIRPS cell
MIN_CROP = 0.5;           % tile must be >50% cropland
OUTFILE  = 'drought_tiles.mat';

% Band positions in the exported stack
B_IMG   = 1:6;            % B2 B3 B4 B8 B11 B12
B_NDVI  = 7;
B_Z     = 8;
B_LABEL = 9;
B_CROP  = 10;

files  = arrayfun(@(y) fullfile(DATADIR, sprintf('drought_%d.tif', y)), ...
                  YEARS, 'UniformOutput', false);
exists = cellfun(@isfile, files);

if ~any(exists)
    error('No drought_YYYY.tif files found in %s\\', DATADIR);
end
if ~all(exists)
    fprintf('MISSING: %s\n', files{~exists});
    fprintf('Continuing with %d of %d years.\n\n', sum(exists), numel(YEARS));
end

YEARS = YEARS(exists);
files = files(exists);

% =========================================================================
% PASS 1 -- NDVI climatology for VCI
% Only band 7 is read, so this stays light on memory.
% Zeros mean "no clear observation" (cloud gap or outside the cropland
% mask), so they are excluded rather than dragging the minimum down.
% =========================================================================

fprintf('pass 1: NDVI climatology\n');
ndviMin = []; ndviMax = [];

for k = 1:numel(files)
    nd = single(readgeoraster(files{k}, 'Bands', B_NDVI));
    nd(nd == 0) = NaN;

    if isempty(ndviMin)
        ndviMin = nd;
        ndviMax = nd;
    else
        if ~isequal(size(nd), size(ndviMin))
            error(['%s has a different size to the first file. All exports ' ...
                   'must share one region, scale and CRS.'], files{k});
        end
        ndviMin = min(ndviMin, nd, 'omitnan');
        ndviMax = max(ndviMax, nd, 'omitnan');
    end
    fprintf('  %d read\n', YEARS(k));
end

ndviRange = max(ndviMax - ndviMin, 1);   % guard against divide-by-zero
clear nd ndviMax

% =========================================================================
% PASS 2 -- tiling
% =========================================================================

fprintf('\npass 2: tiling\n');

X = zeros(TILE, TILE, 6, 0, 'int16');
Y = []; YR = []; FEAT = []; Z = [];

for k = 1:numel(files)
    A = readgeoraster(files{k});          % H x W x 10, int16
    [H, W, nb] = size(A);
    if nb < 10
        error('%s has %d bands, expected 10. Re-run the export.', files{k}, nb);
    end

    % VCI for this year, as a percentage, from the pass-1 climatology.
    %
    % The zero-to-NaN line below is NOT optional and was missing in the
    % first version. A cloud-masked pixel comes back as NDVI = 0. Pass 1
    % excludes those from the climatology, but without the same exclusion
    % here they enter VCI as 100*(0 - ndviMin)/range -- roughly -50, not
    % NaN, so 'omitnan' does not drop them and they poison the tile mean.
    % The size of the error scales with how cloudy the tile was, which
    % injects noise correlated with cloudiness rather than with drought.
    % NDVI's mean is only pulled toward zero by the same pixels, so the
    % bug hurt VCI far more than NDVI and made VCI look far worse than it
    % is. Same treatment is applied to the NDVI mean below for consistency.
    nd  = single(A(:,:,B_NDVI));
    nd(nd == 0) = NaN;
    vci = 100 * (nd - ndviMin) ./ ndviRange;
    zz  = single(A(:,:,B_Z)) / 100;       % rainfall anomaly, in sigma

    nr = floor(H / TILE);
    nc = floor(W / TILE);

    buf  = zeros(TILE, TILE, 6, nr*nc, 'int16');
    yb   = zeros(nr*nc, 1);
    fb   = zeros(nr*nc, 2);
    zb   = zeros(nr*nc, 1);
    kept = 0;

    for i = 1:nr
        for j = 1:nc
            r = (i-1)*TILE + (1:TILE);
            c = (j-1)*TILE + (1:TILE);

            msk = A(r, c, B_CROP) == 1;
            if mean(msk, 'all') < MIN_CROP, continue, end

            lab = A(r, c, B_LABEL);
            lab = lab(msk);
            if numel(unique(lab)) ~= 1, continue, end  % straddles a CHIRPS cell

            ndTile  = nd(r, c);
            vciTile = vci(r, c);
            zTile   = zz(r, c);
            ndVals  = ndTile(msk);
            vciVals = vciTile(msk);
            zVals   = zTile(msk);
            if all(isnan(vciVals)) || all(isnan(ndVals)), continue, end

            kept = kept + 1;
            buf(:, :, :, kept) = A(r, c, B_IMG);
            yb(kept) = double(lab(1));
            zb(kept) = mean(zVals, 'omitnan');
            fb(kept, :) = [mean(ndVals, 'omitnan') / 10000, ...
                           mean(vciVals, 'omitnan')];
        end
    end

    X    = cat(4, X, buf(:, :, :, 1:kept));
    Y    = [Y;  yb(1:kept)];                           %#ok<AGROW>
    Z    = [Z;  zb(1:kept)];                           %#ok<AGROW>
    YR   = [YR; repmat(YEARS(k), kept, 1)];            %#ok<AGROW>
    FEAT = [FEAT; fb(1:kept, :)];                      %#ok<AGROW>

    fprintf('  %d: %5d tiles kept of %d candidates\n', YEARS(k), kept, nr*nc);
end

if isempty(Y)
    error('No tiles produced. Check the .tif files in data\.');
end

Y = categorical(Y, [0 1], {'normal', 'drought'});

% =========================================================================
% THE CHECKPOINT -- distribution of the regression target by year
% =========================================================================

fprintf('\n%-6s %7s %8s %8s %8s %8s %8s\n', ...
        'year', 'n', 'min z', 'p25', 'median', 'p75', 'max z');
for k = 1:numel(YEARS)
    m = YR == YEARS(k);
    if ~any(m), continue, end
    p = prctile(Z(m), [0 25 50 75 100]);
    fprintf('%-6d %7d %8.2f %8.2f %8.2f %8.2f %8.2f\n', YEARS(k), sum(m), p);
end
p = prctile(Z, [0 25 50 75 100]);
fprintf('%-6s %7d %8.2f %8.2f %8.2f %8.2f %8.2f\n', 'all', numel(Z), p);

fprintf('\nspread of z WITHIN each year (what a per-year model must explain):\n');
for k = 1:numel(YEARS)
    m = YR == YEARS(k);
    if ~any(m), continue, end
    fprintf('  %d  sd = %.2f\n', YEARS(k), std(Z(m)));
end
fprintf('  pooled sd = %.2f\n', std(Z));

save(OUTFILE, 'X', 'Y', 'Z', 'YR', 'FEAT', '-v7.3');
fprintf('\nSaved %s (%d tiles)\n', OUTFILE, numel(Z));
