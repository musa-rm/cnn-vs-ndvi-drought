% =========================================================================
% s06_baselines.m
% Re-scores the index baselines after the VCI zero-handling fix in s02.
%
% Only FEAT changed. X and Z are untouched, so the CNN results from s04 and
% s05 remain valid and do not need re-running.
%
% Also reports the diagnostics that were outstanding:
%   - how many tiles the bug would have affected
%   - whether each model's predictions actually vary, or collapse to a
%     constant (an R2 near zero means something very different in each case)
%
% Seconds to run.
% =========================================================================

clear; clc; rng(42);

load('drought_tiles.mat', 'Z', 'YR', 'FEAT');

TEST_YEARS = [2021 2024];
VAL_YEAR   = 2022;
isTest  = ismember(YR, TEST_YEARS);
isVal   = YR == VAL_YEAR;
isTrain = ~isTest & ~isVal;

zTrain = Z(isTrain); zTest = Z(isTest); yrTest = YR(isTest);
fTrain = FEAT(isTrain,:); fTest = FEAT(isTest,:);

fprintf('NDVI / VCI sanity after the fix\n');
fprintf('  any NaN in FEAT?        %d\n', any(isnan(FEAT(:))));
fprintf('  NDVI range   %.3f .. %.3f\n', min(FEAT(:,1)), max(FEAT(:,1)));
fprintf('  VCI  range   %.1f .. %.1f   (should sit inside 0..100)\n', ...
        min(FEAT(:,2)), max(FEAT(:,2)));
fprintf('  VCI below 0: %d tiles (%.1f%%)\n', ...
        sum(FEAT(:,2) < 0), 100*mean(FEAT(:,2) < 0));
fprintf('  corr(NDVI, VCI) = %.3f  (a monotone per-pixel rescaling;\n', ...
        corr(FEAT(:,1), FEAT(:,2)));
fprintf('                          strongly negative or near zero = still broken)\n\n');

% ---- models -------------------------------------------------------------
mdlN = fitlm(fTrain(:,1), zTrain);
mdlV = fitlm(fTrain(:,2), zTrain);
rf   = TreeBagger(150, fTrain, zTrain, 'Method', 'regression', ...
                  'MinLeafSize', 20, 'OOBPrediction', 'off');

pred.ndvi = predict(mdlN, fTest(:,1));
pred.vci  = predict(mdlV, fTest(:,2));
pred.rf   = predict(rf, fTest);
pred.mean_only = repmat(mean(zTrain), numel(zTest), 1);

names  = {'mean_only','ndvi','vci','rf'};
labels = {'predict train mean','NDVI (linear)','VCI (linear)','Random forest'};

fprintf('HELD-OUT YEARS %s   (%d test tiles)\n', mat2str(TEST_YEARS), numel(zTest));
fprintf('%-22s %8s %8s %9s %10s\n', 'model', 'R2', 'RMSE', 'Spearman', 'pred sd');
for i = 1:numel(names)
    p = pred.(names{i});
    e = p - zTest;
    r2 = 1 - sum(e.^2)/sum((zTest - mean(zTest)).^2);
    fprintf('%-22s %8.3f %8.3f %9.3f %10.3f\n', labels{i}, r2, ...
            sqrt(mean(e.^2)), corr(zTest, p, 'Type', 'Spearman'), std(p));
end
fprintf('%-22s %8s %8s %9s %10.3f\n', '(actual z)', '', '', '', std(zTest));
fprintf(['\nRead "pred sd" against the actual sd. A model whose predictions\n' ...
         'barely vary has not learned anything; one that varies but scores\n' ...
         'R2 ~ 0 has learned something wrong. These are different failures.\n']);

fprintf('\nWITHIN-YEAR ranking (Spearman)\n');
fprintf('%-22s', 'model');
for y = TEST_YEARS, fprintf('%10d', y); end
fprintf('\n');
for i = 2:numel(names)
    fprintf('%-22s', labels{i});
    for y = TEST_YEARS
        m = yrTest == y;
        fprintf('%10.3f', corr(zTest(m), pred.(names{i})(m), 'Type', 'Spearman'));
    end
    fprintf('\n');
end
fprintf('\nCompare VCI here against its pre-fix values of 0.037 and 0.203.\n');

save('results_baselines.mat', 'pred', 'zTest', 'yrTest', 'TEST_YEARS');
fprintf('\nSaved results_baselines.mat\n');
