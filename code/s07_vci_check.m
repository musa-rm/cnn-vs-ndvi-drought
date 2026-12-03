% =========================================================================
% s07_vci_check.m
% Why does VCI correlate NEGATIVELY with rainfall anomaly in 2024?
%
% Hypothesis: VCI normalises each pixel against its own min and max over the
% seven available seasons. 2024 was the wettest season in the record, so for
% a large share of pixels the per-pixel MAXIMUM occurs in 2024 itself. Those
% pixels saturate at VCI = 100 regardless of how wet they were relative to
% their neighbours, which destroys the within-season ranking and can invert
% it.
%
% If that is right we should see, in 2024: a mean VCI far above other years,
% a large fraction of tiles pinned near 100, and a within-year correlation
% between NDVI and VCI that is weak or negative despite VCI being a monotone
% per-pixel rescaling of NDVI.
%
% Seconds to run.
% =========================================================================

clear; clc;

load('drought_tiles.mat', 'Z', 'YR', 'FEAT');
YEARS = unique(YR)';

fprintf('%-6s %8s %9s %9s %9s %12s\n', ...
        'year', 'mean VCI', '%>95', '%<5', 'corr(nd,vci)', 'rho(vci,z)');
for y = YEARS
    m  = YR == y;
    nd = FEAT(m,1); vc = FEAT(m,2); zz = Z(m);
    fprintf('%-6d %8.1f %8.1f%% %8.1f%% %9.3f %12.3f\n', y, ...
            mean(vc), 100*mean(vc > 95), 100*mean(vc < 5), ...
            corr(nd, vc), corr(vc, zz, 'Type', 'Spearman'));
end

fprintf(['\nReading this table:\n' ...
         '  - A year with a high mean VCI and many tiles above 95 is a year\n' ...
         '    that largely DEFINES the per-pixel maximum. VCI cannot rank\n' ...
         '    cells in such a year because most of them are pinned at the top.\n' ...
         '  - corr(ndvi, vci) well below 1 shows how much the per-pixel\n' ...
         '    rescaling reorders cells relative to raw NDVI.\n' ...
         '  - rho(vci, z) is the direct measure: VCI against the target,\n' ...
         '    within that season, no model fitted.\n\n']);

% How concentrated is the per-pixel maximum in one season? Approximated at
% tile level: the season in which each tile reaches its highest NDVI.
tiles = reshape(1:numel(Z), [], 1);
fprintf('Season in which each tile reaches its own maximum NDVI:\n');
nY = numel(YEARS);
nPer = sum(YR == YEARS(1));
if all(arrayfun(@(y) sum(YR == y), YEARS) == nPer)
    % tiles are in the same spatial order within each year, so reshape works
    ndMat = reshape(FEAT(:,1), nPer, nY);   % nPer x nYears
    [~, imax] = max(ndMat, [], 2);
    for j = 1:nY
        fprintf('  %d: %5.1f%% of tiles peak here\n', ...
                YEARS(j), 100*mean(imax == j));
    end
    fprintf(['\nIf one season holds a large share of the peaks, VCI in that\n' ...
             'season is mostly saturated and its ranking is meaningless.\n']);
else
    fprintf('  (tile counts differ by year; skipping this check)\n');
end
