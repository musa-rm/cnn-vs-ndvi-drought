% =========================================================================
% s03_regress.m
% Does a CNN on raw Sentinel-2 reflectance estimate the seasonal rainfall
% anomaly (CHIRPS z) better than the Vegetation Condition Index does?
%
% Regression replaces the original binary drought design because 2019-2025
% was anomalously WET over this box: only 3.1% of tiles fell below z = -0.5
% and two years had none at all, so a drought/normal split could not support
% a held-out-year test. Regression uses every tile and has no class balance
% to go wrong.
%
% Run s02_make_tiles.m first (the version that saves Z).
%
% MEMORY: this machine reported ~2.8 GB free for arrays, so X is never
% loaded whole. It is read from the .mat in chunks and 2x2 average-pooled
% to 32x32 (160 m) on the way in. The target is constant across the whole
% 5 km CHIRPS cell, so detail below 160 m carries little label-relevant
% signal; pooling also quarters CPU training time. Documented as a design
% choice, not a free lunch.
% =========================================================================

clear; clc; rng(42);

MATFILE    = 'drought_tiles.mat';
TEST_YEARS = [2021 2024];   % driest and wettest seasons -- the hard test
VAL_YEAR   = 2022;
CHUNK      = 2000;
POOL       = 2;             % 64 -> 32

mf = matfile(MATFILE);
Z    = mf.Z;
YR   = mf.YR;
FEAT = mf.FEAT;
N    = numel(Z);

isTest  = ismember(YR, TEST_YEARS);
isVal   = YR == VAL_YEAR;
isTrain = ~isTest & ~isVal;

fprintf('train %d | val %d | test %d  (of %d tiles)\n', ...
        sum(isTrain), sum(isVal), sum(isTest), N);
fprintf('train years: %s\n', mat2str(unique(YR(isTrain))'));
fprintf('test  years: %s\n', mat2str(TEST_YEARS));
fprintf('z: train mean %.2f sd %.2f | test mean %.2f sd %.2f\n\n', ...
        mean(Z(isTrain)), std(Z(isTrain)), mean(Z(isTest)), std(Z(isTest)));

zTrain = Z(isTrain);  zVal = Z(isVal);  zTest = Z(isTest);
fTrain = FEAT(isTrain,:);  fVal = FEAT(isVal,:);  fTest = FEAT(isTest,:);

results = struct();

% =========================================================================
% BASELINES -- vegetation indices
% Fitted on train only, applied unchanged to test.
% =========================================================================

mdlNDVI = fitlm(fTrain(:,1), zTrain);
results.ndvi = scoreReg(zTest, predict(mdlNDVI, fTest(:,1)));

mdlVCI = fitlm(fTrain(:,2), zTrain);
results.vci = scoreReg(zTest, predict(mdlVCI, fTest(:,2)));

rf = TreeBagger(150, fTrain, zTrain, 'Method', 'regression', ...
                'MinLeafSize', 20, 'OOBPrediction', 'off');
results.rf = scoreReg(zTest, predict(rf, fTest));

% A model that just predicts the training mean -- the floor any real
% model must beat. Its R2 against the test set is usually negative.
results.mean_only = scoreReg(zTest, repmat(mean(zTrain), numel(zTest), 1));

% =========================================================================
% CNN -- raw 6-band reflectance only. Never sees NDVI or VCI.
% =========================================================================

fprintf('loading and pooling tiles in chunks...\n');
S = 64 / POOL;
xAll = zeros(S, S, 6, N, 'single');
for a = 1:CHUNK:N
    b = min(a + CHUNK - 1, N);
    xc = single(mf.X(:,:,:,a:b)) / 10000;          % reflectance
    n  = b - a + 1;
    xc = reshape(xc, POOL, S, POOL, S, 6, n);
    xc = squeeze(mean(mean(xc, 1), 3));            % 2x2 average pool
    xAll(:,:,:,a:b) = xc;
    fprintf('  %d / %d\n', b, N);
end
clear xc mf

% Standardise each band on TRAIN statistics only
mu = zeros(1,6); sd = zeros(1,6);
for k = 1:6
    band  = xAll(:,:,k,isTrain);
    mu(k) = mean(band(:));
    sd(k) = std(band(:));
    xAll(:,:,k,:) = (xAll(:,:,k,:) - mu(k)) / max(sd(k), 1e-6);
end
clear band

% Standardise the target too, so the loss is well scaled. Predictions are
% converted back before any metric is computed.
zMu = mean(zTrain); zSd = std(zTrain);
tTrain = single((zTrain - zMu) / zSd);
tVal   = single((zVal   - zMu) / zSd);

xTrain = xAll(:,:,:,isTrain);
xVal   = xAll(:,:,:,isVal);
xTest  = xAll(:,:,:,isTest);
clear xAll

layers = [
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

options = trainingOptions('adam', ...
    'InitialLearnRate', 1e-3, ...
    'MaxEpochs', 20, ...
    'MiniBatchSize', 128, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {xVal, tVal}, ...
    'ValidationFrequency', 40, ...
    'ValidationPatience', 5, ...
    'OutputNetwork', 'best-validation', ...
    'Plots', 'training-progress', ...
    'Metrics', 'rmse', ...
    'Verbose', true, ...
    'ExecutionEnvironment', 'cpu');

net = trainnet(xTrain, tTrain, layers, 'mse', options);

pTest = double(predict(net, xTest)) * zSd + zMu;    % back to sigma units
results.cnn = scoreReg(zTest, pTest);

% =========================================================================
% LEAKAGE DIAGNOSTIC
% Same CNN architecture, but a RANDOM split instead of held-out years.
% Tiles from one season look alike, so a random split lets the model match
% a test tile to its own year. The gap between this and the held-out-year
% number is the inflation most papers in this area never check for.
% =========================================================================

fprintf('\nleakage diagnostic: same model, random split\n');
perm  = randperm(N);
nTr   = round(0.70*N); nVa = round(0.15*N);
rTr   = perm(1:nTr); rVa = perm(nTr+1:nTr+nVa); rTe = perm(nTr+nVa+1:end);

xR = cat(4, xTrain, xVal, xTest);     % reassemble in train/val/test order
zR = [zTrain; zVal; zTest];
% map the random indices onto that reassembled order
ord = [find(isTrain); find(isVal); find(isTest)];
[~, back] = sort(ord);                % back(i) = position of tile i in xR
rTrP = back(rTr); rVaP = back(rVa); rTeP = back(rTe);

tR = single((zR - zMu) / zSd);
optR = options;
optR.ValidationData = {xR(:,:,:,rVaP), tR(rVaP)};
optR.Plots = 'none';
netR = trainnet(xR(:,:,:,rTrP), tR(rTrP), layers, 'mse', optR);
pR = double(predict(netR, xR(:,:,:,rTeP))) * zSd + zMu;
results.cnn_randomsplit = scoreReg(zR(rTeP), pR);
clear xR

% =========================================================================
% REPORT
% =========================================================================

names  = {'mean_only', 'ndvi', 'vci', 'rf', 'cnn'};
labels = {'predict train mean', 'NDVI (linear)', 'VCI (linear)', ...
          'Random forest (NDVI+VCI)', 'CNN (raw 6 bands)'};

fprintf('\nHELD-OUT YEARS %s\n', mat2str(TEST_YEARS));
fprintf('%-28s %8s %8s %8s %9s\n', 'model', 'R2', 'RMSE', 'MAE', 'Spearman');
for i = 1:numel(names)
    r = results.(names{i});
    fprintf('%-28s %8.3f %8.3f %8.3f %9.3f\n', ...
            labels{i}, r.r2, r.rmse, r.mae, r.rho);
end
r = results.cnn_randomsplit;
fprintf('\n%-28s %8.3f %8.3f %8.3f %9.3f   <- inflated, for comparison only\n', ...
        'CNN (RANDOM split)', r.r2, r.rmse, r.mae, r.rho);

% --- WITHIN-YEAR skill ---------------------------------------------------
% Most of the variance in z is BETWEEN seasons (year medians span ~2.4
% sigma) rather than within one (sd 0.41-1.16). Pooled R2 is therefore
% dominated by whether the model guesses each season's overall level, which
% it has never seen. What a drought-monitoring user actually needs is the
% ranking WITHIN a season: which cells are driest this year. Spearman rho
% computed separately per test year answers that, with the between-year
% offset removed.
fprintf('\nWITHIN-YEAR ranking (Spearman rho, computed separately per test year)\n');
fprintf('%-28s', 'model');
for y = TEST_YEARS, fprintf('%10d', y); end
fprintf('\n');
for i = 2:numel(names)
    fprintf('%-28s', labels{i});
    for y = TEST_YEARS
        m = (YR(isTest) == y);
        fprintf('%10.3f', corr(zTest(m), results.(names{i}).pred(m), ...
                               'Type', 'Spearman'));
    end
    fprintf('\n');
end

% --- secondary: relative "driest quintile" classification ----------------
% Not meteorological drought -- the period was wet. This asks whether the
% models can rank the driest fifth of cell-seasons.
thr = prctile(zTrain, 20);
truth = zTest <= thr;
fprintf('\nSECONDARY: driest-quintile ranking (threshold z <= %.2f, %d of %d test tiles)\n', ...
        thr, sum(truth), numel(truth));
fprintf('%-28s %10s %8s\n', 'model', 'PR-AUC', 'F1@thr');
for nm = {'vci', 'rf', 'cnn'}
    p = results.(nm{1}).pred;
    ap = avgPrecision(truth, -p);            % lower predicted z = drier
    pr = (p <= thr);
    tp = sum(pr & truth); fp = sum(pr & ~truth); fn = sum(~pr & truth);
    f1 = 2*tp / max(2*tp + fp + fn, 1);
    fprintf('%-28s %10.3f %8.3f\n', nm{1}, ap, f1);
end

% --- figures -------------------------------------------------------------
figure('Name','Predicted vs actual','Position',[100 100 900 300]);
for i = 1:3
    nm = {'vci','rf','cnn'}; nm = nm{i};
    subplot(1,3,i);
    scatter(zTest, results.(nm).pred, 4, 'filled', 'MarkerFaceAlpha', 0.15);
    hold on; lim = [min(zTest) max(zTest)]; plot(lim, lim, 'k--');
    xlabel('actual z'); ylabel('predicted z');
    title(sprintf('%s  R^2=%.3f', nm, results.(nm).r2));
    axis square; grid on
end
saveas(gcf, 'fig_regression.png');

save('results_regression.mat', 'results', 'TEST_YEARS', 'VAL_YEAR', ...
     'mu', 'sd', 'zMu', 'zSd');
save('cnn_regress.mat', 'net', 'mu', 'sd', 'zMu', 'zSd');
fprintf('\nSaved results_regression.mat, cnn_regress.mat, fig_regression.png\n');


% =========================================================================
function s = scoreReg(actual, pred)
    actual = double(actual(:)); pred = double(pred(:));
    e      = pred - actual;
    s.pred = pred;
    s.rmse = sqrt(mean(e.^2));
    s.mae  = mean(abs(e));
    s.r2   = 1 - sum(e.^2) / sum((actual - mean(actual)).^2);
    s.rho  = corr(actual, pred, 'Type', 'Spearman');
end

function ap = avgPrecision(truth, score)
% Average precision, tie-safe. perfcurve's AUC for a custom
% precision/recall criterion misbehaves when many samples share a score.
    truth = logical(truth(:)); score = double(score(:));
    [ss, ord] = sort(score, 'descend');
    t    = truth(ord);
    tpc  = cumsum(t); fpc = cumsum(~t);
    prec = tpc ./ max(tpc + fpc, 1);
    rec  = tpc / max(sum(truth), 1);
    last = [diff(ss) ~= 0; true];
    prec = prec(last); rec = rec(last);
    ap   = sum(diff([0; rec]) .* prec);
end
