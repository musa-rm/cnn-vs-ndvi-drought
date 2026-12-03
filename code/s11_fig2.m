% =========================================================================
% s11_fig2.m
% Redraws Figure 2 only. The version in s09 passed multi-line tick labels
% built with sprintf('\n'), which MATLAB flattened into three wrong labels
% ("CNN", "held-out seasons", "CNN"). Fixed by using single-line labels and
% a two-row cell for the ones that need a second line.
%
% Reads results_final.mat. Seconds to run -- no retraining.
% =========================================================================

clear; clc;
R = load('results_final.mat');

f2 = figure('Position', [100 100 640 440], 'Color', 'w');
hold on

vals = {R.A.r2, R.B.r2, R.C.r2};
mu   = cellfun(@mean, vals);

bar(1:3, mu, 0.55, 'FaceColor', [0.78 0.81 0.85], 'EdgeColor', 'k', ...
    'LineWidth', 0.8);

for k = 1:3
    v = vals{k};
    rng(k);                                   % reproducible jitter
    scatter(repmat(k, numel(v), 1) + 0.10*randn(numel(v),1), v, ...
            46, [0.15 0.15 0.15], 'filled', 'MarkerFaceAlpha', 0.85);
end

yline(0, 'k-', 'LineWidth', 1);

% Two-row tick labels: a 2 x N cell, printed with compose, is the reliable
% way to get a line break in a tick label.
labs = {'CNN', 'CNN', 'band means'; ...
        'held-out seasons', 'random split', 'held-out seasons'};
set(gca, 'XTick', 1:3, ...
         'XTickLabel', strtrim(sprintf('%s\\newline%s\n', labs{:})), ...
         'TickLabelInterpreter', 'tex');
xlim([0.4 3.6]);
ylabel('R^2 on held-out data');
title({'Same architecture, same split sizes, three seeds.', ...
       'Only the evaluation protocol differs.'}, 'FontWeight', 'normal');
box on; grid on

% Annotate the gap, which is the point of the figure.
yl = ylim;
text(1.5, mu(2)*0.62, sprintf('\\Delta R^2 = %+.3f', mu(2)-mu(1)), ...
     'HorizontalAlignment', 'center', 'FontSize', 11);
plot([1 2], [mu(2)*0.72 mu(2)*0.72], 'k-', 'LineWidth', 0.8);
plot([1 1], [mu(1)+0.01 mu(2)*0.72], 'k:', 'LineWidth', 0.8);
plot([2 2], [mu(2)-0.01 mu(2)*0.72], 'k:', 'LineWidth', 0.8);

exportgraphics(f2, 'fig2_leakage.png', 'Resolution', 300);
fprintf('rewrote fig2_leakage.png\n');
fprintf('  A %.3f | B %.3f | C %.3f | B-A %+.3f\n', mu(1), mu(2), mu(3), mu(2)-mu(1));
