% =========================================================================
% s09_figures.m
% Produces the two figures for the paper.
%
% Figure 1 (three panels)
%   (a) CNN, held-out seasons: predicted vs actual anomaly, points coloured
%       by test season. This is the central figure of the paper: it shows
%       the prediction collapse and, more importantly, that the two test
%       seasons separate along the x axis but overlap along the y axis.
%   (b) NDVI, same axes, for comparison.
%   (c) VCI's within-season rank correlation with the anomaly, one bar per
%       season, with a zero line. The sign instability, in one picture.
%
% Figure 2
%   The leakage result: R2 by arm, three seeds each, with the seed spread
%   shown as individual points rather than only error bars.
%
% Needs: drought_tiles.mat, results_baselines.mat, results_final.mat
%
% The CNN panel needs per-tile predictions, which s08 does not save (it
% stores only summary statistics). This script therefore retrains ONE CNN
% -- arm A, seed 1, identical settings -- purely to recover its predictions.
% That costs about 10 minutes. The R2 it prints should match A.r2(1) from
% s08; if it does not, something is not reproducible and that is worth
% knowing before publication.
% =========================================================================

clear; clc;

MATFILE    = 'drought_tiles.mat';
TEST_YEARS = [2021 2024];
VAL_YEAR   = 2022;
CHUNK      = 2000;
POOL       = 2;
SEED       = 1;

load('results_baselines.mat', 'pred', 'zTest', 'yrTest');
have_final = isfile('results_final.mat');
if have_final
    R = load('results_final.mat');
end

mf = matfile(MATFILE);
Z = mf.Z;  YR = mf.YR;  FEAT = mf.FEAT;
N = numel(Z);

isTest  = ismember(YR, TEST_YEARS);
isVal   = YR == VAL_YEAR;
isTrain = ~isTest & ~isVal;

% ---- load and pool, as in s08 -------------------------------------------
S = 64 / POOL;
xAll = zeros(S, S, 6, N, 'single');
fprintf('loading and pooling...\n');
for a = 1:CHUNK:N
    b  = min(a + CHUNK - 1, N);
    xc = single(mf.X(:,:,:,a:b)) / 10000;
    n  = b - a + 1;
    xc = reshape(xc, POOL, S, POOL, S, 6, n);
    xAll(:,:,:,a:b) = squeeze(mean(mean(xc, 1), 3));
end
clear xc mf
fprintf('done\n\n');

layersCNN = [
    imageInputLayer([S S 6], 'Normalization', 'none')
    convolution2dLayer(3, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    convolution2dLayer(3, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    convolution2dLayer(3, 128, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    globalAveragePooling2dLayer
    dropoutLayer(0.3)
    fullyConnectedLayer(1)];

fprintf('retraining arm A seed %d to recover predictions...\n', SEED);
[pCNN, zt] = runCNN(xAll, Z, find(isTrain), find(isVal), find(isTest), ...
                    layersCNN, SEED, S);

e   = pCNN - zt;
r2  = 1 - sum(e.^2)/sum((zt - mean(zt)).^2);
fprintf('  this run R2 = %.3f\n', r2);
if have_final
    fprintf('  s08 A.r2(1)  = %.3f   (should match)\n', R.A.r2(1));
end

% =========================================================================
% FIGURE 1
% =========================================================================
f1 = figure('Position', [100 100 1250 380], 'Color', 'w');
lim = [-3.5 5];
c21 = [0.85 0.33 0.10];   % 2021, the dry season
c24 = [0.00 0.45 0.74];   % 2024, the wet season

% --- (a) CNN -------------------------------------------------------------
subplot(1,3,1); hold on
m21 = yrTest == 2021;  m24 = yrTest == 2024;
scatter(zt(m21), pCNN(m21), 4, c21, 'filled', 'MarkerFaceAlpha', 0.18);
scatter(zt(m24), pCNN(m24), 4, c24, 'filled', 'MarkerFaceAlpha', 0.18);
plot(lim, lim, 'k--', 'LineWidth', 1);
axis([lim lim]); axis square; box on; grid on
xlabel('actual anomaly z'); ylabel('predicted z');
title(sprintf('(a)  CNN, held-out seasons   R^2 = %.3f', r2), ...
      'FontWeight', 'normal');
legend({'2021', '2024', '1:1'}, 'Location', 'northwest', 'Box', 'off');

% --- (b) NDVI ------------------------------------------------------------
subplot(1,3,2); hold on
pN = pred.ndvi;
eN = pN - zTest;
r2N = 1 - sum(eN.^2)/sum((zTest - mean(zTest)).^2);
scatter(zTest(m21), pN(m21), 4, c21, 'filled', 'MarkerFaceAlpha', 0.18);
scatter(zTest(m24), pN(m24), 4, c24, 'filled', 'MarkerFaceAlpha', 0.18);
plot(lim, lim, 'k--', 'LineWidth', 1);
axis([lim lim]); axis square; box on; grid on
xlabel('actual anomaly z'); ylabel('predicted z');
title(sprintf('(b)  NDVI, held-out seasons   R^2 = %.3f', r2N), ...
      'FontWeight', 'normal');

% --- (c) VCI sign instability -------------------------------------------
subplot(1,3,3); hold on
YEARS = unique(YR)';
rhoV = zeros(size(YEARS));
for j = 1:numel(YEARS)
    m = YR == YEARS(j);
    rhoV(j) = corr(FEAT(m,2), Z(m), 'Type', 'Spearman');
end
bh = bar(YEARS, rhoV, 0.6);
bh.FaceColor = 'flat';
for j = 1:numel(YEARS)
    if rhoV(j) < 0, bh.CData(j,:) = c21; else, bh.CData(j,:) = c24; end
end
yline(0, 'k-', 'LineWidth', 1);
ylim([-0.5 0.4]); box on; grid on
xlabel('season'); ylabel('Spearman \rho (VCI, z) within season');
title('(c)  VCI changes sign between seasons', 'FontWeight', 'normal');

exportgraphics(f1, 'fig1_predictions.png', 'Resolution', 300);
fprintf('\nwrote fig1_predictions.png\n');

% =========================================================================
% FIGURE 2 -- the leakage result
% =========================================================================
if have_final
    f2 = figure('Position', [100 100 560 420], 'Color', 'w');
    hold on
    vals = {R.A.r2, R.B.r2, R.C.r2};
    labs = {sprintf('CNN\nheld-out seasons'), ...
            sprintf('CNN\nrandom split'), ...
            sprintf('band means\nheld-out seasons')};
    mu = cellfun(@mean, vals);
    bar(1:3, mu, 0.55, 'FaceColor', [0.75 0.78 0.82], 'EdgeColor', 'k');
    for k = 1:3
        v = vals{k};
        scatter(repmat(k, numel(v), 1) + 0.12*randn(numel(v),1), v, ...
                42, 'k', 'filled', 'MarkerFaceAlpha', 0.8);
    end
    yline(0, 'k-', 'LineWidth', 1);
    set(gca, 'XTick', 1:3, 'XTickLabel', labs);
    ylabel('R^2 on held-out data');
    title({'Same architecture, same split sizes,', ...
           'three seeds. Only the protocol differs.'}, ...
          'FontWeight', 'normal');
    box on; grid on
    exportgraphics(f2, 'fig2_leakage.png', 'Resolution', 300);
    fprintf('wrote fig2_leakage.png\n');
else
    fprintf('\nresults_final.mat not found -- skipping Figure 2.\n');
    fprintf('Run s08_final first, then re-run this script.\n');
end

save('fig_data.mat', 'pCNN', 'zt', 'yrTest', 'rhoV', 'YEARS', 'r2', 'r2N');
fprintf('\nSaved fig_data.mat\n');


% =========================================================================
% local functions
% =========================================================================

function [p, zt] = runCNN(xAll, Z, iTr, iVa, iTe, layers, seed, S)
    rng(seed);
    xs = xAll;
    for k = 1:6
        bk = xs(:,:,k,iTr);
        m = mean(bk(:)); sdv = std(bk(:));
        xs(:,:,k,:) = (xs(:,:,k,:) - m) / max(sdv, 1e-6);
    end
    zmu = mean(Z(iTr)); zsd = std(Z(iTr));
    aug = imageDataAugmenter('RandXReflection', true, 'RandYReflection', true);
    ds  = augmentedImageDatastore([S S 6], xs(:,:,:,iTr), ...
                                  single((Z(iTr)-zmu)/zsd), ...
                                  'DataAugmentation', aug);
    o = trainingOptions('adam', ...
        'InitialLearnRate', 1e-3, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropPeriod', 10, ...
        'LearnRateDropFactor', 0.3, ...
        'MaxEpochs', 30, ...
        'MiniBatchSize', 128, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {xs(:,:,:,iVa), single((Z(iVa)-zmu)/zsd)}, ...
        'ValidationFrequency', 60, ...
        'ValidationPatience', 8, ...
        'OutputNetwork', 'best-validation', ...
        'Plots', 'none', ...
        'Metrics', 'rmse', ...
        'Verbose', true, ...
        'VerboseFrequency', 240, ...
        'ExecutionEnvironment', 'cpu');
    net = trainnet(ds, layers, 'mse', o);
    p   = double(predict(net, xs(:,:,:,iTe))) * zsd + zmu;
    zt  = Z(iTe);
end
