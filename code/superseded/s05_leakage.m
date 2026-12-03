% =========================================================================
% s05_leakage.m
% Turns the headline comparison into a controlled experiment, and adds the
% one baseline that was missing.
%
% Problem 1 fixed here. In s03 the random-split model trained on 14,092
% tiles while the held-out-season model trained on 11,533. It had 22% more
% data AND leakage, so the gap could not be attributed to the split alone.
% Here the random split is partitioned into EXACTLY 11,533 / 2,866 / 5,733 --
% the same sizes as the temporal split. The only remaining difference is
% whether test tiles come from seasons the model has seen.
%
% Problem 2 fixed here. That number was a single run. Three seeds now, each
% drawing its own random partition, so the spread covers both split and
% initialisation variance.
%
% Problem 3 (missing baseline). A model with the same SPECTRAL information
% but no spatial structure: an MLP on the six per-band tile means. If it
% matches the CNN, then spatial structure contributes nothing here and the
% CNN's failure is not an architecture problem.
%
% Run after s02. Expect roughly 50 minutes on CPU.
% =========================================================================

clear; clc;

MATFILE    = 'drought_tiles.mat';
TEST_YEARS = [2021 2024];
VAL_YEAR   = 2022;
CHUNK      = 2000;
POOL       = 2;
SEEDS      = [1 2 3];
MAXEPOCHS  = 30;

mf = matfile(MATFILE);
Z = mf.Z;  YR = mf.YR;
N = numel(Z);

isTest  = ismember(YR, TEST_YEARS);
isVal   = YR == VAL_YEAR;
isTrain = ~isTest & ~isVal;

nTr = sum(isTrain); nVa = sum(isVal); nTe = sum(isTest);
fprintf('temporal split sizes: train %d | val %d | test %d  (total %d)\n', ...
        nTr, nVa, nTe, N);
fprintf('random splits below use these EXACT sizes.\n\n');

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

% six per-band tile means, for the no-spatial-structure baseline
bandMeans = squeeze(mean(mean(xAll, 1), 2))';     % N x 6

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

layersMLP = [
    featureInputLayer(6, 'Normalization', 'none')
    fullyConnectedLayer(64)
    reluLayer
    dropoutLayer(0.3)
    fullyConnectedLayer(32)
    reluLayer
    fullyConnectedLayer(1)];

% =========================================================================
% A. RANDOM SPLIT, SIZE-MATCHED, 3 SEEDS
% =========================================================================
r2R = zeros(numel(SEEDS),1); rhoR = zeros(numel(SEEDS),1);

for s = 1:numel(SEEDS)
    rng(SEEDS(s));
    fprintf('=== random split, seed %d ===\n', SEEDS(s));

    p   = randperm(N);
    iTr = p(1:nTr);
    iVa = p(nTr+1 : nTr+nVa);
    iTe = p(nTr+nVa+1 : nTr+nVa+nTe);

    % standardise on THIS split's training tiles only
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
    opts = mkopts(xs(:,:,:,iVa), single((Z(iVa)-zmu)/zsd), 'none');

    net = trainnet(ds, layersCNN, 'mse', opts);
    pr  = double(predict(net, xs(:,:,:,iTe))) * zsd + zmu;
    zt  = Z(iTe);
    e   = pr - zt;
    r2R(s)  = 1 - sum(e.^2)/sum((zt - mean(zt)).^2);
    rhoR(s) = corr(zt, pr, 'Type', 'Spearman');
    fprintf('  R2 %.3f | rho %.3f\n\n', r2R(s), rhoR(s));
    clear xs ds net
end

% =========================================================================
% B. NO-SPATIAL-STRUCTURE BASELINE, held-out seasons, 3 seeds
% Same spectral information as the CNN, no spatial structure at all.
% =========================================================================
mTr = bandMeans(isTrain,:); mVa = bandMeans(isVal,:); mTe = bandMeans(isTest,:);
bmu = mean(mTr,1); bsd = std(mTr,0,1);
mTr = (mTr-bmu)./bsd; mVa = (mVa-bmu)./bsd; mTe = (mTe-bmu)./bsd;

zTrain = Z(isTrain); zVal = Z(isVal); zTest = Z(isTest);
yrTest = YR(isTest);
zmu = mean(zTrain); zsd = std(zTrain);

r2M = zeros(numel(SEEDS),1);
rhoMYear = zeros(numel(SEEDS), numel(TEST_YEARS));

for s = 1:numel(SEEDS)
    rng(SEEDS(s));
    fprintf('=== band-means MLP, seed %d ===\n', SEEDS(s));
    opts = mkopts(single(mVa), single((zVal-zmu)/zsd), 'none');
    net  = trainnet(single(mTr), single((zTrain-zmu)/zsd), layersMLP, 'mse', opts);
    pr   = double(predict(net, single(mTe))) * zsd + zmu;
    e    = pr - zTest;
    r2M(s) = 1 - sum(e.^2)/sum((zTest - mean(zTest)).^2);
    for j = 1:numel(TEST_YEARS)
        mm = yrTest == TEST_YEARS(j);
        rhoMYear(s,j) = corr(zTest(mm), pr(mm), 'Type', 'Spearman');
    end
    fprintf('  R2 %.3f | per-year rho %s\n\n', r2M(s), mat2str(round(rhoMYear(s,:),3)));
end

% =========================================================================
fprintf('\n============ CONTROLLED LEAKAGE COMPARISON ============\n');
fprintf('Both arms: 11,533 train / 2,866 val / 5,733 test, same architecture,\n');
fprintf('same hyperparameters, same augmentation, 3 seeds each.\n\n');
fprintf('  RANDOM split      R2 %.3f +/- %.3f   rho %.3f +/- %.3f\n', ...
        mean(r2R), std(r2R), mean(rhoR), std(rhoR));
fprintf('  (held-out seasons: take the CNN figure from s04_log.txt)\n');
fprintf('  individual seeds: %s\n', mat2str(round(r2R',3)));

fprintf('\n============ DOES SPATIAL STRUCTURE HELP? ============\n');
fprintf('Band-means MLP, held-out seasons, no spatial structure at all:\n');
fprintf('  pooled R2 %.3f +/- %.3f\n', mean(r2M), std(r2M));
for j = 1:numel(TEST_YEARS)
    fprintf('  within-%d rho %.3f +/- %.3f\n', TEST_YEARS(j), ...
            mean(rhoMYear(:,j)), std(rhoMYear(:,j)));
end
fprintf(['\nIf these match the CNN, the CNN did not fail as an architecture --\n' ...
         'there is simply no spatial signal to exploit at this label resolution.\n']);

save('results_leakage.mat', 'r2R', 'rhoR', 'r2M', 'rhoMYear', 'SEEDS', ...
     'nTr', 'nVa', 'nTe');
fprintf('\nSaved results_leakage.mat\n');


% =========================================================================
% local functions (MATLAB requires these at the end of a script)
% =========================================================================

function o = mkopts(valX, valT, plots)
    o = trainingOptions('adam', ...
        'InitialLearnRate', 1e-3, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropPeriod', 10, ...
        'LearnRateDropFactor', 0.3, ...
        'MaxEpochs', 30, ...
        'MiniBatchSize', 128, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {valX, valT}, ...
        'ValidationFrequency', 60, ...
        'ValidationPatience', 8, ...
        'OutputNetwork', 'best-validation', ...
        'Plots', plots, ...
        'Metrics', 'rmse', ...
        'Verbose', true, ...
        'VerboseFrequency', 180, ...
        'ExecutionEnvironment', 'cpu');
end
