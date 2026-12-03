% =========================================================================
% s08_final.m
% The complete experiment in one run, so both arms share identical
% preprocessing and the data is loaded and pooled only once.
%
%   ARM A  held-out seasons (2021, 2024), 3 seeds
%   ARM B  random split at EXACTLY the same sizes, 3 seeds
%   ARM C  band-means MLP on held-out seasons, 3 seeds
%          (same spectral information, no spatial structure)
%
% Why one script: s04 and s05 each spent ~2 minutes loading and pooling
% 20,132 tiles, and ran the two arms under separately written code. Running
% them together removes any chance that a preprocessing difference, rather
% than the split, explains the gap.
%
% Also reports prediction standard deviations. An R2 near zero means two
% very different things depending on whether the model's predictions vary
% at all.
%
% Expect roughly 1.5 to 2 hours on CPU. Nothing is written until the end,
% apart from the diary.
% =========================================================================

clear; clc;

MATFILE    = 'drought_tiles.mat';
TEST_YEARS = [2021 2024];
VAL_YEAR   = 2022;
CHUNK      = 2000;
POOL       = 2;
SEEDS      = [1 2 3];

mf = matfile(MATFILE);
Z = mf.Z;  YR = mf.YR;  FEAT = mf.FEAT;
N = numel(Z);

isTest  = ismember(YR, TEST_YEARS);
isVal   = YR == VAL_YEAR;
isTrain = ~isTest & ~isVal;
nTr = sum(isTrain); nVa = sum(isVal); nTe = sum(isTest);

fprintf('split sizes: train %d | val %d | test %d  (total %d)\n', nTr, nVa, nTe, N);
fprintf('both arms use these exact sizes\n\n');

% ---- load and pool once -------------------------------------------------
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

bandMeans = squeeze(mean(mean(xAll, 1), 2))';   % N x 6, for ARM C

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

yrTest = YR(isTest);

% =========================================================================
% ARM A -- held-out seasons
% =========================================================================
A.r2 = zeros(3,1); A.rho = zeros(3,1); A.sd = zeros(3,1);
A.rhoYear = zeros(3, numel(TEST_YEARS));

iTrA = find(isTrain); iVaA = find(isVal); iTeA = find(isTest);
for s = 1:numel(SEEDS)
    fprintf('=== ARM A (held-out seasons) seed %d ===\n', SEEDS(s));
    [p, zt] = runCNN(xAll, Z, iTrA, iVaA, iTeA, layersCNN, SEEDS(s), S);
    [A.r2(s), A.rho(s), A.sd(s)] = scoreIt(zt, p);
    for j = 1:numel(TEST_YEARS)
        m = yrTest == TEST_YEARS(j);
        A.rhoYear(s,j) = corr(zt(m), p(m), 'Type', 'Spearman');
    end
    fprintf('  R2 %.3f | rho %.3f | per-year %s\n\n', ...
            A.r2(s), A.rho(s), mat2str(round(A.rhoYear(s,:),3)));
end

% =========================================================================
% ARM B -- random split, same sizes
% =========================================================================
B.r2 = zeros(3,1); B.rho = zeros(3,1); B.sd = zeros(3,1);
for s = 1:numel(SEEDS)
    fprintf('=== ARM B (random split, size-matched) seed %d ===\n', SEEDS(s));
    rng(SEEDS(s) + 100);
    pm   = randperm(N);
    iTrB = pm(1:nTr);
    iVaB = pm(nTr+1 : nTr+nVa);
    iTeB = pm(nTr+nVa+1 : nTr+nVa+nTe);
    [p, zt] = runCNN(xAll, Z, iTrB, iVaB, iTeB, layersCNN, SEEDS(s), S);
    [B.r2(s), B.rho(s), B.sd(s)] = scoreIt(zt, p);
    fprintf('  R2 %.3f | rho %.3f\n\n', B.r2(s), B.rho(s));
end

% =========================================================================
% ARM C -- band means, no spatial structure, held-out seasons
% =========================================================================
C.r2 = zeros(3,1); C.rho = zeros(3,1); C.sd = zeros(3,1);
C.rhoYear = zeros(3, numel(TEST_YEARS));

mTr = bandMeans(isTrain,:); mVa = bandMeans(isVal,:); mTe = bandMeans(isTest,:);
bmu = mean(mTr,1); bsd = std(mTr,0,1);
mTr = (mTr-bmu)./bsd; mVa = (mVa-bmu)./bsd; mTe = (mTe-bmu)./bsd;
zTr = Z(isTrain); zVa = Z(isVal); zTe = Z(isTest);
zmu = mean(zTr); zsd = std(zTr);

for s = 1:numel(SEEDS)
    fprintf('=== ARM C (band means, no spatial) seed %d ===\n', SEEDS(s));
    rng(SEEDS(s));
    o = opts(single(mVa), single((zVa-zmu)/zsd));
    net = trainnet(single(mTr), single((zTr-zmu)/zsd), layersMLP, 'mse', o);
    p = double(predict(net, single(mTe))) * zsd + zmu;
    [C.r2(s), C.rho(s), C.sd(s)] = scoreIt(zTe, p);
    for j = 1:numel(TEST_YEARS)
        m = yrTest == TEST_YEARS(j);
        C.rhoYear(s,j) = corr(zTe(m), p(m), 'Type', 'Spearman');
    end
    fprintf('  R2 %.3f | per-year %s\n\n', C.r2(s), mat2str(round(C.rhoYear(s,:),3)));
end

% =========================================================================
fprintf('\n================= FINAL =================\n');
fprintf('all arms: %d train / %d val / %d test, same architecture,\n', nTr, nVa, nTe);
fprintf('same hyperparameters, same augmentation, 3 seeds each.\n');
fprintf('actual sd of test z: %.3f\n\n', std(Z(isTest)));

fprintf('%-34s %16s %16s %10s\n', 'arm', 'R2', 'Spearman', 'pred sd');
fprintf('%-34s %7.3f +/-%.3f %7.3f +/-%.3f %10.3f\n', ...
        'A  CNN, held-out seasons', mean(A.r2), std(A.r2), ...
        mean(A.rho), std(A.rho), mean(A.sd));
fprintf('%-34s %7.3f +/-%.3f %7.3f +/-%.3f %10.3f\n', ...
        'B  CNN, random split', mean(B.r2), std(B.r2), ...
        mean(B.rho), std(B.rho), mean(B.sd));
fprintf('%-34s %7.3f +/-%.3f %7.3f +/-%.3f %10.3f\n', ...
        'C  band means, held-out seasons', mean(C.r2), std(C.r2), ...
        mean(C.rho), std(C.rho), mean(C.sd));

fprintf('\nLEAKAGE EFFECT (B minus A), the controlled figure:\n');
fprintf('  R2        %+.3f  (%.3f -> %.3f)\n', ...
        mean(B.r2)-mean(A.r2), mean(A.r2), mean(B.r2));
fprintf('  Spearman  %+.3f  (%.3f -> %.3f)\n', ...
        mean(B.rho)-mean(A.rho), mean(A.rho), mean(B.rho));

fprintf('\nWITHIN-YEAR Spearman, held-out seasons:\n');
fprintf('%-34s', 'arm');
for y = TEST_YEARS, fprintf('%16d', y); end
fprintf('\n');
fprintf('%-34s', 'A  CNN');
for j = 1:numel(TEST_YEARS)
    fprintf('%9.3f +/-%.3f', mean(A.rhoYear(:,j)), std(A.rhoYear(:,j)));
end
fprintf('\n%-34s', 'C  band means');
for j = 1:numel(TEST_YEARS)
    fprintf('%9.3f +/-%.3f', mean(C.rhoYear(:,j)), std(C.rhoYear(:,j)));
end
fprintf('\n%-34s %9.3f        %9.3f\n', 'NDVI (from s06, deterministic)', 0.462, 0.619);

fprintf(['\nIf A and C are close, spatial structure contributes nothing at this\n' ...
         'label resolution and the CNN did not fail as an architecture.\n' ...
         'If NDVI beats both, the indices carry what signal there is.\n']);

save('results_final.mat', 'A', 'B', 'C', 'SEEDS', 'TEST_YEARS', ...
     'VAL_YEAR', 'nTr', 'nVa', 'nTe');
fprintf('\nSaved results_final.mat\n');


% =========================================================================
% local functions
% =========================================================================

function o = opts(valX, valT)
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
        'Plots', 'none', ...
        'Metrics', 'rmse', ...
        'Verbose', true, ...
        'VerboseFrequency', 240, ...
        'ExecutionEnvironment', 'cpu');
end

function [p, zt] = runCNN(xAll, Z, iTr, iVa, iTe, layers, seed, S)
    rng(seed);
    % standardise on this split's training tiles only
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
    o   = opts(xs(:,:,:,iVa), single((Z(iVa)-zmu)/zsd));
    net = trainnet(ds, layers, 'mse', o);
    p   = double(predict(net, xs(:,:,:,iTe))) * zsd + zmu;
    zt  = Z(iTe);
end

function [r2, rho, psd] = scoreIt(zt, p)
    e   = p - zt;
    r2  = 1 - sum(e.^2)/sum((zt - mean(zt)).^2);
    rho = corr(zt, p, 'Type', 'Spearman');
    psd = std(p);
end
