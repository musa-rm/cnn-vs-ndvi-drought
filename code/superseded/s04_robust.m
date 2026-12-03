% =========================================================================
% s04_robust.m
% Hardens the central claim from s03 before it goes into a paper.
%
% Three things s03 left open:
%   1. ONE CNN run. With R2 around zero for everything, a single seed can't
%      distinguish "no advantage" from noise. Here: 3 seeds, mean +/- sd.
%   2. NO AUGMENTATION. The obvious reviewer objection to a negative result
%      is that the network was undertrained. Horizontal and vertical flips
%      are physically valid for nadir satellite tiles and cost nothing.
%   3. The driest-quintile test in s03 was WRONG: it took the 20th-percentile
%      threshold from the training years and applied it to test years of
%      different wetness, so 45% of test tiles fell below it. Fixed here by
%      setting the threshold within each test year.
%
% Run after s02_make_tiles.m. Expect roughly 45 minutes on CPU.
% =========================================================================

clear; clc;

MATFILE    = 'drought_tiles.mat';
TEST_YEARS = [2021 2024];
VAL_YEAR   = 2022;
CHUNK      = 2000;
POOL       = 2;
SEEDS      = [1 2 3];
MAXEPOCHS  = 30;        % higher than s03; early stopping decides the rest

mf = matfile(MATFILE);
Z = mf.Z;  YR = mf.YR;  FEAT = mf.FEAT;
N = numel(Z);

isTest  = ismember(YR, TEST_YEARS);
isVal   = YR == VAL_YEAR;
isTrain = ~isTest & ~isVal;

zTrain = Z(isTrain); zVal = Z(isVal); zTest = Z(isTest);
yrTest = YR(isTest);

fprintf('train %d | val %d | test %d\n\n', ...
        sum(isTrain), sum(isVal), sum(isTest));

% ---- load and pool ------------------------------------------------------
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

mu = zeros(1,6); sd = zeros(1,6);
for k = 1:6
    band = xAll(:,:,k,isTrain);
    mu(k) = mean(band(:)); sd(k) = std(band(:));
    xAll(:,:,k,:) = (xAll(:,:,k,:) - mu(k)) / max(sd(k), 1e-6);
end
clear band

xTrain = xAll(:,:,:,isTrain);
xVal   = xAll(:,:,:,isVal);
xTest  = xAll(:,:,:,isTest);
clear xAll

zMu = mean(zTrain); zSd = std(zTrain);
tTrain = single((zTrain - zMu) / zSd);
tVal   = single((zVal   - zMu) / zSd);

% ---- flips: valid for nadir tiles, 4x the effective data ----------------
aug = imageDataAugmenter('RandXReflection', true, 'RandYReflection', true);
dsTrain = augmentedImageDatastore([S S 6], xTrain, tTrain, ...
                                  'DataAugmentation', aug);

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

r2s = zeros(numel(SEEDS), 1);
rhoPooled = zeros(numel(SEEDS), 1);
rhoYear = zeros(numel(SEEDS), numel(TEST_YEARS));
preds = zeros(numel(zTest), numel(SEEDS));

for s = 1:numel(SEEDS)
    rng(SEEDS(s));
    fprintf('=== seed %d ===\n', SEEDS(s));
    opts = trainingOptions('adam', ...
        'InitialLearnRate', 1e-3, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropPeriod', 10, ...
        'LearnRateDropFactor', 0.3, ...
        'MaxEpochs', MAXEPOCHS, ...
        'MiniBatchSize', 128, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {xVal, tVal}, ...
        'ValidationFrequency', 60, ...
        'ValidationPatience', 8, ...
        'OutputNetwork', 'best-validation', ...
        'Plots', 'none', ...
        'Metrics', 'rmse', ...
        'Verbose', true, ...
        'VerboseFrequency', 120, ...
        'ExecutionEnvironment', 'cpu');

    net = trainnet(dsTrain, layers, 'mse', opts);
    p = double(predict(net, xTest)) * zSd + zMu;
    preds(:,s) = p;

    e = p - zTest;
    r2s(s) = 1 - sum(e.^2) / sum((zTest - mean(zTest)).^2);
    rhoPooled(s) = corr(zTest, p, 'Type', 'Spearman');
    for j = 1:numel(TEST_YEARS)
        m = yrTest == TEST_YEARS(j);
        rhoYear(s,j) = corr(zTest(m), p(m), 'Type', 'Spearman');
    end
    fprintf('  R2 %.3f | rho %.3f | per-year %s\n\n', ...
            r2s(s), rhoPooled(s), mat2str(round(rhoYear(s,:),3)));
end

% ---- deterministic baselines -------------------------------------------
fTrain = FEAT(isTrain,:); fTest = FEAT(isTest,:);
pNDVI = predict(fitlm(fTrain(:,1), zTrain), fTest(:,1));
pVCI  = predict(fitlm(fTrain(:,2), zTrain), fTest(:,2));

base = struct();
base.ndvi = pNDVI; base.vci = pVCI; base.cnn = mean(preds, 2);

% =========================================================================
% REPORT
% =========================================================================
fprintf('\n==================== HARDENED RESULTS ====================\n');
fprintf('CNN across %d seeds, with flip augmentation:\n', numel(SEEDS));
fprintf('  pooled R2      %.3f +/- %.3f   (individual: %s)\n', ...
        mean(r2s), std(r2s), mat2str(round(r2s',3)));
fprintf('  pooled Spearman %.3f +/- %.3f\n', mean(rhoPooled), std(rhoPooled));
for j = 1:numel(TEST_YEARS)
    fprintf('  within-%d rho   %.3f +/- %.3f\n', TEST_YEARS(j), ...
            mean(rhoYear(:,j)), std(rhoYear(:,j)));
end

fprintf('\nBaselines (deterministic), within-year Spearman:\n');
for nm = {'ndvi','vci'}
    fprintf('  %-5s', nm{1});
    for j = 1:numel(TEST_YEARS)
        m = yrTest == TEST_YEARS(j);
        fprintf('  %d: %.3f', TEST_YEARS(j), ...
                corr(zTest(m), base.(nm{1})(m), 'Type', 'Spearman'));
    end
    fprintf('\n');
end

% ---- FIXED driest-quintile test ----------------------------------------
% Threshold set WITHIN each test year, so "driest fifth" means what it says.
fprintf('\nDriest fifth of cells, threshold set within each test year:\n');
fprintf('%-6s %-6s %10s %10s\n', 'year', 'model', 'PR-AUC', 'base rate');
for j = 1:numel(TEST_YEARS)
    m   = yrTest == TEST_YEARS(j);
    zt  = zTest(m);
    thr = prctile(zt, 20);
    truth = zt <= thr;
    for nm = {'ndvi','vci','cnn'}
        p  = base.(nm{1})(m);
        ap = avgPrecision(truth, -p);
        fprintf('%-6d %-6s %10.3f %10.3f\n', TEST_YEARS(j), nm{1}, ap, mean(truth));
    end
end

save('results_hardened.mat', 'r2s', 'rhoPooled', 'rhoYear', 'preds', ...
     'base', 'zTest', 'yrTest', 'TEST_YEARS');
fprintf('\nSaved results_hardened.mat\n');


function ap = avgPrecision(truth, score)
    truth = logical(truth(:)); score = double(score(:));
    [ss, ord] = sort(score, 'descend');
    t = truth(ord);
    tpc = cumsum(t); fpc = cumsum(~t);
    prec = tpc ./ max(tpc + fpc, 1);
    rec  = tpc / max(sum(truth), 1);
    last = [diff(ss) ~= 0; true];
    ap = sum(diff([0; rec(last)]) .* prec(last));
end
