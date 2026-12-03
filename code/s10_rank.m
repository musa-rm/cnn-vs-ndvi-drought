% =========================================================================
% s10_rank.m
% The experiment the paper is currently missing.
%
% WHY THIS EXISTS
% s08 trains every model to predict the ABSOLUTE seasonal anomaly z. Section
% 5.1 argues that this is close to impossible across unseen seasons, because
% most of the variance in z is a per-season offset that the imagery cannot
% contain. If that argument is right, then s08 handicapped the CNN by asking
% it an unanswerable question, and a reviewer will say so.
%
% The fair question is the one §5.2 says is operationally meaningful anyway:
% within a season, can the model rank which cells are driest? So train on a
% target with the season offset removed.
%
%   target  zs_i = (z_i - mean(z in its season)) / sd(z in its season)
%
% For the TRAINING seasons this is just a relabelling, using only those
% seasons' own statistics. Nothing from the test seasons enters training.
%
% Evaluation is within-season Spearman against the raw z. Spearman is
% invariant to any increasing affine transform, so evaluating against raw z
% and against standardised z give identical numbers -- which means the
% test-season mean and sd are never needed and never used.
%
% The comparison is against NDVI's within-season Spearman from s06:
%   2021  0.462     2024  0.619
%
% Three arms, three seeds:
%   D   CNN on the de-offset target
%   E   band-means MLP on the de-offset target  (architecture control)
%   F   NDVI linear on the de-offset target     (seconds; sanity check that
%       the relabelling does not by itself change the baseline's ranking)
%
% About 45 minutes on CPU. Run after s08_final.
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
yrTest  = YR(isTest);
zTest   = Z(isTest);

% ---- the de-offset target ----------------------------------------------
% Each season standardised against its own mean and sd. Computed per season
% independently, so no season's statistics touch any other season.
ZS = zeros(N, 1);
YEARS = unique(YR)';
fprintf('%-6s %8s %8s\n', 'season', 'mean z', 'sd z');
for y = YEARS
    m = YR == y;
    mu = mean(Z(m)); sd = std(Z(m));
    ZS(m) = (Z(m) - mu) / sd;
    fprintf('%-6d %8.3f %8.3f\n', y, mu, sd);
end
fprintf(['\nThe spread of those season means is the variance s08 was asking\n' ...
         'the models to explain from imagery. It is now removed from the\n' ...
         'target, and only the within-season spread remains.\n\n']);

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

bandMeans = squeeze(mean(mean(xAll, 1), 2))';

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

iTr = find(isTrain); iVa = find(isVal); iTe = find(isTest);

% =========================================================================
% ARM D -- CNN on the de-offset target
% =========================================================================
D.rhoYear = zeros(numel(SEEDS), numel(TEST_YEARS));
D.rhoAll  = zeros(numel(SEEDS), 1);

for s = 1:numel(SEEDS)
    fprintf('=== ARM D (CNN, de-offset target) seed %d ===\n', SEEDS(s));
    p = runCNN(xAll, ZS, iTr, iVa, iTe, layersCNN, SEEDS(s), S);
    [D.rhoYear(s,:), D.rhoAll(s)] = rankScore(zTest, p, yrTest, TEST_YEARS);
    fprintf('  within-year rho %s | pooled %.3f\n\n', ...
            mat2str(round(D.rhoYear(s,:),3)), D.rhoAll(s));
end

% =========================================================================
% ARM E -- band means on the de-offset target
% =========================================================================
E.rhoYear = zeros(numel(SEEDS), numel(TEST_YEARS));
E.rhoAll  = zeros(numel(SEEDS), 1);

mTr = bandMeans(isTrain,:); mVa = bandMeans(isVal,:); mTe = bandMeans(isTest,:);
bmu = mean(mTr,1); bsd = std(mTr,0,1);
mTr = (mTr-bmu)./bsd; mVa = (mVa-bmu)./bsd; mTe = (mTe-bmu)./bsd;

for s = 1:numel(SEEDS)
    fprintf('=== ARM E (band means, de-offset target) seed %d ===\n', SEEDS(s));
    rng(SEEDS(s));
    o   = opts(single(mVa), single(ZS(isVal)));
    net = trainnet(single(mTr), single(ZS(isTrain)), layersMLP, 'mse', o);
    p   = double(predict(net, single(mTe)));
    [E.rhoYear(s,:), E.rhoAll(s)] = rankScore(zTest, p, yrTest, TEST_YEARS);
    fprintf('  within-year rho %s | pooled %.3f\n\n', ...
            mat2str(round(E.rhoYear(s,:),3)), E.rhoAll(s));
end

% =========================================================================
% ARM F -- NDVI linear on the de-offset target
% =========================================================================
mdl  = fitlm(FEAT(isTrain,1), ZS(isTrain));
pF   = predict(mdl, FEAT(isTest,1));
[F.rhoYear, F.rhoAll] = rankScore(zTest, pF, yrTest, TEST_YEARS);

% =========================================================================
fprintf('\n================= RANKING WITHIN SEASON =================\n');
fprintf('Spearman rho against the actual anomaly, computed separately\n');
fprintf('within each held-out season. Higher is better; 0 is no skill.\n\n');

fprintf('%-38s', 'model');
for y = TEST_YEARS, fprintf('%16d', y); end
fprintf('%14s\n', 'pooled');

fprintf('%-38s', 'D  CNN, de-offset target');
for j = 1:numel(TEST_YEARS)
    fprintf('%9.3f +/-%.3f', mean(D.rhoYear(:,j)), std(D.rhoYear(:,j)));
end
fprintf('%8.3f +/-%.3f\n', mean(D.rhoAll), std(D.rhoAll));

fprintf('%-38s', 'E  band means, de-offset target');
for j = 1:numel(TEST_YEARS)
    fprintf('%9.3f +/-%.3f', mean(E.rhoYear(:,j)), std(E.rhoYear(:,j)));
end
fprintf('%8.3f +/-%.3f\n', mean(E.rhoAll), std(E.rhoAll));

fprintf('%-38s', 'F  NDVI, de-offset target');
fprintf('%9.3f       %9.3f       ', F.rhoYear(1), F.rhoYear(2));
fprintf('%8.3f\n', F.rhoAll);

fprintf('%-38s%9.3f       %9.3f\n', ...
        'NDVI, absolute target (s06)', 0.462, 0.619);

fprintf(['\nHOW TO READ THIS\n' ...
         'If D now beats NDVI, the s08 result was an artefact of asking for\n' ...
         'absolute anomaly and the paper changes substantially: the CNN does\n' ...
         'have an advantage, but only on the task that is actually posable.\n' ...
         'If D still only matches NDVI, the conclusion holds under the\n' ...
         'fairest framing available and is much harder to argue with.\n' ...
         'If D matches E, spatial structure still contributes nothing.\n']);

save('results_rank.mat', 'D', 'E', 'F', 'SEEDS', 'TEST_YEARS');
fprintf('\nSaved results_rank.mat\n');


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

function p = runCNN(xAll, T, iTr, iVa, iTe, layers, seed, S)
    rng(seed);
    xs = xAll;
    for k = 1:6
        bk = xs(:,:,k,iTr);
        m = mean(bk(:)); sdv = std(bk(:));
        xs(:,:,k,:) = (xs(:,:,k,:) - m) / max(sdv, 1e-6);
    end
    aug = imageDataAugmenter('RandXReflection', true, 'RandYReflection', true);
    ds  = augmentedImageDatastore([S S 6], xs(:,:,:,iTr), ...
                                  single(T(iTr)), 'DataAugmentation', aug);
    o   = opts(xs(:,:,:,iVa), single(T(iVa)));
    net = trainnet(ds, layers, 'mse', o);
    p   = double(predict(net, xs(:,:,:,iTe)));
end

function [rhoYear, rhoAll] = rankScore(zt, p, yrTest, TEST_YEARS)
    rhoYear = zeros(1, numel(TEST_YEARS));
    for j = 1:numel(TEST_YEARS)
        m = yrTest == TEST_YEARS(j);
        rhoYear(j) = corr(zt(m), p(m), 'Type', 'Spearman');
    end
    rhoAll = mean(rhoYear);
end
