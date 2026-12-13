% ECD-HFL figures for the CMES manuscript (MATLAB R2026b).
%
% Inputs (folder data/): all_runs.csv and curves.csv from the finished XTraffic 2023
% campaign, and latency_payload.csv written by the Python reference code.
% The script recomputes the per-method statistics from the raw runs, evaluates the
% payload and round-latency model of Proposition 1 for the Orange hierarchy, checks both
% against the campaign files, and writes one vector PDF and one EPS file per panel.
% No figure carries a title; captions are set in LaTeX.
%
% Run from this folder:  >> ecdhfl_cmes_figures
function ecdhfl_cmes_figures()
    here = fileparts(mfilename('fullpath'));
    dataDir = fullfile(here, 'data');
    outPdf = fullfile(here, 'pdf'); outEps = fullfile(here, 'eps');
    if ~exist(outPdf, 'dir'), mkdir(outPdf); end
    if ~exist(outEps, 'dir'), mkdir(outEps); end
    set(groot, 'defaultAxesFontName', 'Helvetica', 'defaultAxesFontSize', 8, ...
        'defaultTextFontName', 'Helvetica', 'defaultLegendFontSize', 7.5, ...
        'defaultLineLineWidth', 1.2, 'defaultAxesTickDir', 'in', 'defaultAxesBox', 'on', ...
        'defaultAxesLineWidth', 0.6);
    S = styles();
    runs = readtable(fullfile(dataDir, 'all_runs.csv'), 'TextType', 'string');
    curves = readtable(fullfile(dataDir, 'curves.csv'), 'TextType', 'string');
    logFile = fullfile(here, 'matlab_check.txt');
    fid = fopen(logFile, 'w'); cleaner = onCleanup(@() fclose(fid));
    fprintf(fid, 'ECD-HFL MATLAB check, %s, MATLAB %s\n\n', char(datetime('now')), version);

    main = runs(runs.run == runs.method, :);
    report_means(fid, main, S);

    regions = {'orange', 'eastbay', 'la'};
    letters = {'a', 'b', 'c'};
    for r = 1:numel(regions)
        fig_convergence(curves, regions{r}, S, outPdf, outEps, ['fig2' letters{r} '_convergence_' regions{r}]);
        fig_relative(main, regions{r}, S, outPdf, outEps, ['fig3' letters{r} '_relative_' regions{r}]);
    end
    fig_context_size(runs, S, outPdf, outEps, 'fig4a_context_size');
    L = latency_table();
    check_latency(fid, L, fullfile(dataDir, 'latency_payload.csv'));
    fig_latency(L, S, outPdf, outEps, 'fig4b_round_latency');
    P = payload_table(runs, fid);
    fig_payload(P, S, outPdf, outEps, 'fig4c_payload');
    fprintf(fid, '\nFigures written to %s\n', outPdf);
    fprintf('Done. See %s\n', logFile);
end

% ------------------------------------------------------------------ styles
function S = styles()
    S.names  = ["local", "fedavg", "hfl", "fogft", "proxyctx", "ecd_noft", "ecdhfl"];
    S.labels = ["Local", "FedAvg", "HFL", "FogFT", "ProxyCtx", "ECD-noFT", "ECD-HFL"];
    % Okabe and Ito colour-blind-safe palette
    S.colors = [0.60 0.60 0.60; 0.50 0.50 0.50; 0.00 0.00 0.00; 0.80 0.47 0.65; ...
                0.90 0.62 0.00; 0.34 0.71 0.91; 0.84 0.37 0.00];
    S.markers = ["none", "none", "o", "s", "d", "^", "v"];
    S.W = 3.3; S.H = 2.35;  % panel size in inches (two panels per row at 0.49\textwidth)
end

function k = idx(S, name)
    k = find(S.names == name, 1);
end

function f = new_panel(S)
    f = figure('Units', 'inches', 'Position', [1 1 S.W S.H], 'Color', 'w', 'Visible', 'off');
end

function save_panel(f, name, outPdf, outEps)
    exportgraphics(f, fullfile(outPdf, [name '.pdf']), 'ContentType', 'vector');
    exportgraphics(f, fullfile(outEps, [name '.eps']), 'ContentType', 'vector');
    close(f);
end

% ------------------------------------------------------------------ statistics
function report_means(fid, main, S)
    fprintf(fid, 'Test metrics, mean over seeds (mph; MAPE in percent)\n');
    fprintf(fid, '%-8s %-9s %5s %8s %8s %8s %8s %8s %8s\n', 'region', 'method', 'seeds', ...
        'MAE', 'RMSE', 'MAPE', 'MAE15', 'MAE60', 'MAEinc');
    for reg = unique(main.region)'
        for k = 1:numel(S.names)
            sel = main.region == reg & main.method == S.names(k);
            if ~any(sel), continue; end
            T = main(sel, :);
            fprintf(fid, '%-8s %-9s %5d %8.4f %8.4f %8.3f %8.4f %8.4f %8.4f\n', reg, S.names(k), ...
                height(T), mean(T.mae_all), mean(T.rmse_all), mean(T.mape_all), ...
                mean(T.mae_15min), mean(T.mae_60min), mean(T.mae_incident));
        end
    end
end

% ------------------------------------------------------------------ Fig. 2
function fig_convergence(curves, region, S, outPdf, outEps, name)
    f = new_panel(S); ax = axes(f); hold(ax, 'on');
    order = ["fedavg", "hfl", "fogft", "proxyctx", "ecd_noft", "ecdhfl"];
    for nm = order
        sel = curves.region == region & curves.run == nm;
        if ~any(sel), continue; end
        G = groupsummary(curves(sel, :), 'round', 'mean', 'val_mae');
        k = idx(S, nm);
        plot(ax, G.round, G.mean_val_mae, '-', 'Color', S.colors(k, :), 'Marker', S.markers(k), ...
            'MarkerSize', 3.5, 'MarkerFaceColor', 'w', 'DisplayName', S.labels(k));
    end
    xlabel(ax, 'Cloud Round'); ylabel(ax, 'Validation MAE (mph)');
    xlim(ax, [1 12]); xticks(ax, 1:12);
    ax.YLim = ax.YLim + [-0.01 0.01] * diff(ax.YLim);
    legend(ax, 'Location', 'northeast', 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8]);
    save_panel(f, name, outPdf, outEps);
end

% ------------------------------------------------------------------ Fig. 3
function fig_relative(main, region, S, outPdf, outEps, name)
    metrics = ["mae_15min", "mae_30min", "mae_60min", "mae_incident", "mae_all"];
    mLabels = {'15 Min', '30 Min', '60 Min', 'Incident', 'All'};
    show = ["fogft", "proxyctx", "ecd_noft", "ecdhfl"];
    R = main(main.region == region, :);
    base = R(R.method == "hfl", :);
    Y = []; lab = strings(0); cols = zeros(0, 3);
    for nm = show
        T = R(R.method == nm, :);
        if isempty(T), continue; end
        y = zeros(numel(metrics), 1);
        for j = 1:numel(metrics)
            y(j) = 100 * (mean(T.(metrics(j))) / mean(base.(metrics(j))) - 1);
        end
        Y = [Y y]; %#ok<AGROW>
        k = idx(S, nm); lab(end + 1) = S.labels(k); cols(end + 1, :) = S.colors(k, :); %#ok<AGROW>
    end
    f = new_panel(S); ax = axes(f); hold(ax, 'on');
    b = bar(ax, 1:numel(metrics), Y, 'grouped', 'EdgeColor', 'none', 'BarWidth', 0.85);
    for k = 1:numel(b)
        b(k).FaceColor = cols(k, :); b(k).DisplayName = lab(k);
    end
    yline(ax, 0, 'k-', 'LineWidth', 0.6, 'HandleVisibility', 'off');
    xticks(ax, 1:numel(metrics)); xticklabels(ax, mLabels);
    xlabel(ax, 'Forecast Horizon'); ylabel(ax, 'MAE Change vs. HFL (%)');
    lo = min(0, min(Y(:))); hi = max(0, max(Y(:))); rg = hi - lo;
    ylim(ax, [lo - 0.08 * rg, hi + 0.55 * rg]);
    legend(ax, 'Location', 'north', 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8], ...
        'NumColumns', min(2, numel(b)));
    save_panel(f, name, outPdf, outEps);
end

% ------------------------------------------------------------------ Fig. 4a
function fig_context_size(runs, S, outPdf, outEps, name)
    O = runs(runs.region == "orange" & runs.seed == 0, :);
    E = sortrows(O(O.method == "ecdhfl", :), 'm');
    hfl = O.mae_all(O.run == "hfl"); fog = O.mae_all(O.run == "fogft");
    f = new_panel(S); ax = axes(f); hold(ax, 'on');
    k = idx(S, "ecdhfl");
    plot(ax, E.m, E.mae_all, '-', 'Color', S.colors(k, :), 'Marker', 'v', 'MarkerSize', 5, ...
        'MarkerFaceColor', S.colors(k, :), 'DisplayName', 'ECD-HFL');
    yline(ax, hfl, '--', 'Color', S.colors(idx(S, "hfl"), :), 'DisplayName', 'HFL');
    yline(ax, fog, ':', 'Color', S.colors(idx(S, "fogft"), :), 'LineWidth', 1.4, 'DisplayName', 'FogFT');
    set(ax, 'XScale', 'log'); xticks(ax, [2 4 8 16]); xlim(ax, [1.6 20]);
    xlabel(ax, 'Context Size (m)'); ylabel(ax, 'Test MAE (mph)');
    ylim(ax, [1.755 1.820]);
    legend(ax, 'Location', 'east', 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8]);
    save_panel(f, name, outPdf, outEps);
end

% ------------------------------------------------------------------ Proposition 1
function c = orange_hierarchy()
    c.N = 990; c.E = 33; c.F = 3; c.D = 4844; c.tau = 10; c.kf = 2; c.kc = 2; c.B = 16; c.b = 32;
    c.tau_fog = 10; c.R = 12;
    c.delta_s = 1e-3; c.delta_psi = 1e-4; c.delta_f = 5e-3;
    c.set(1) = struct('name', "6G", 'W', 400e6, 'P_ul', 0.2, 'P_dl', 1.0, 'd', 300, 'R_bh', 10e9, 'R_core', 100e9);
    c.set(2) = struct('name', "5G", 'W', 100e6, 'P_ul', 0.2, 'P_dl', 1.0, 'd', 300, 'R_bh', 1e9, 'R_core', 10e9);
end

function R = link_rate(W, n, P, d)
    % Eq. (6): OFDMA share of W among n users, path loss rho0*d^-alpha, noise -174 dBm/Hz
    N0 = 10^((-174 - 30) / 10); rho0 = 10^(-30 / 10); alpha = 3.5;
    snr = n * P * rho0 * d^(-alpha) / (N0 * W);
    R = (W / n) * log2(1 + snr);
end

function T = round_latency(c, s, m, context, delta_f)
    Rul = link_rate(s.W, round(c.N / c.E), s.P_ul, s.d);
    Rdl = link_rate(s.W, 1, s.P_dl, s.d);
    ctx = context * c.B * m; grad = ctx;
    step = c.delta_s + context * c.delta_psi + ctx * c.b / s.R_bh + ctx * c.b / Rdl ...
        + grad * c.b / Rul + grad * c.b / s.R_bh;
    edge = c.tau * step + c.D * c.b / Rul + c.D * c.b / Rdl;
    fog = 2 * c.D * c.b / s.R_bh + c.tau_fog * delta_f;
    T = c.kc * (c.kf * edge + fog) + 2 * c.D * c.b / s.R_core;
end

function L = latency_table()
    c = orange_hierarchy(); rows = {};
    for s = c.set
        rows(end + 1, :) = {s.name, "hfl", 0, round_latency(c, s, 1, 0, 0)}; %#ok<AGROW>
        for m = [2 4 8 16 32]
            rows(end + 1, :) = {s.name, "ecdhfl", m, round_latency(c, s, m, 1, c.delta_f)}; %#ok<AGROW>
            rows(end + 1, :) = {s.name, "ecd_noft", m, round_latency(c, s, m, 1, 0)}; %#ok<AGROW>
        end
    end
    L = cell2table(rows, 'VariableNames', {'setting', 'method', 'm', 'latency_s'});
end

function check_latency(fid, L, refFile)
    ref = readtable(refFile, 'TextType', 'string');
    d = zeros(height(L), 1);
    for i = 1:height(L)
        j = ref.setting == L.setting(i) & ref.method == L.method(i) & ref.m == L.m(i);
        d(i) = abs(L.latency_s(i) - ref.latency_s(j));
    end
    fprintf(fid, '\nRound latency (ms), Proposition 1, Orange hierarchy\n');
    for i = 1:height(L)
        fprintf(fid, '%-3s %-9s m=%-3d %8.2f\n', L.setting(i), L.method(i), L.m(i), 1e3 * L.latency_s(i));
    end
    fprintf(fid, 'Largest difference from the Python reference: %.3g ms\n', 1e3 * max(d));
end

function fig_latency(L, S, outPdf, outEps, name)
    f = new_panel(S); ax = axes(f); hold(ax, 'on');
    ms = [2 4 8 16 32];
    sty = {'-', '--'}; sets = ["6G", "5G"];
    for q = 1:2
        for nm = ["ecdhfl", "ecd_noft"]
            k = idx(S, nm);
            y = arrayfun(@(m) L.latency_s(L.setting == sets(q) & L.method == nm & L.m == m), ms);
            plot(ax, ms, 1e3 * y, sty{q}, 'Color', S.colors(k, :), 'Marker', S.markers(k), ...
                'MarkerSize', 3.5, 'MarkerFaceColor', 'w', 'DisplayName', S.labels(k) + " (" + sets(q) + ")");
        end
        h = 1e3 * L.latency_s(L.setting == sets(q) & L.method == "hfl");
        plot(ax, ms, h * ones(size(ms)), sty{q}, 'Color', S.colors(idx(S, "hfl"), :), ...
            'DisplayName', "HFL (" + sets(q) + ")");
    end
    set(ax, 'XScale', 'log'); xticks(ax, ms); xlim(ax, [1.7 38]);
    xlabel(ax, 'Context Size (m)'); ylabel(ax, 'Round Latency (ms)');
    ylim(ax, [0 300]);
    legend(ax, 'Location', 'northwest', 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8], 'NumColumns', 2, ...
        'FontSize', 6.5);
    save_panel(f, name, outPdf, outEps);
end

% ------------------------------------------------------------------ Fig. 4c
function out = payload_round(c, method, m)
    H = c.tau * c.kf * c.kc; re = c.kf * c.kc; Db = c.D * c.b;
    out = struct('ul', 0, 'dl', 0, 'bh', 0, 'core', 0, 'ctx', 0);
    if method == "local", return; end
    if method == "fedavg"
        out.ul = re * c.N * Db; out.bh = re * (c.N + c.E) * Db;
        out.core = re * (c.N + c.E) * Db; out.dl = re * c.E * Db;
        return;
    end
    out.ul = re * c.N * Db; out.dl = re * c.E * Db; out.bh = c.kc * 2 * c.E * Db; out.core = 2 * c.F * Db;
    if any(method == ["ecdhfl", "ecd_noft", "proxyctx"])
        out.ctx = 2 * H * c.E * c.B * m * c.b;
    end
    if any(method == ["ecdhfl", "ecd_noft"])
        out.ctx = out.ctx + H * c.N * c.B * m * c.b + H * c.E * c.B * m * c.b;
    end
end

function P = payload_table(runs, fid)
    c = orange_hierarchy();
    names = ["fedavg", "hfl", "fogft", "proxyctx", "ecd_noft", "ecdhfl"];
    P = zeros(numel(names), 5);
    fprintf(fid, '\nPayload per run, Orange, R = %d cloud rounds (Gbit)\n', c.R);
    for i = 1:numel(names)
        p = payload_round(c, names(i), 8);
        P(i, :) = c.R * [p.ul p.dl p.bh p.core p.ctx] / 1e9;
        meas = runs.bits_total(runs.region == "orange" & runs.run == names(i) & runs.seed == 0) / 1e9;
        fprintf(fid, '%-9s model %7.3f  logged %7.3f\n', names(i), sum(P(i, :)), meas);
    end
    h = sum(P(2, :)); e = sum(P(6, :)); fa = sum(P(1, :));
    fprintf(fid, 'ECD-HFL over HFL: %+.1f %%   FedAvg over HFL: x%.2f\n', 100 * (e / h - 1), fa / h);
end

function fig_payload(P, S, outPdf, outEps, name)
    names = ["fedavg", "hfl", "fogft", "proxyctx", "ecd_noft", "ecdhfl"];
    lab = arrayfun(@(n) S.labels(idx(S, n)), names);
    f = new_panel(S); ax = axes(f); hold(ax, 'on');
    b = bar(ax, 1:numel(names), P, 'stacked', 'EdgeColor', 'none', 'BarWidth', 0.65);
    cls = {'Sensor Uplink', 'AP Downlink', 'Backhaul', 'Core', 'Context Traffic'};
    cc = [0.00 0.45 0.70; 0.34 0.71 0.91; 0.00 0.62 0.45; 0.94 0.89 0.26; 0.84 0.37 0.00];
    for k = 1:numel(b)
        b(k).FaceColor = cc(k, :); b(k).DisplayName = cls{k};
    end
    xticks(ax, 1:numel(names)); xticklabels(ax, lab); xtickangle(ax, 30);
    ylabel(ax, 'Payload per Run (Gbit)'); xlabel(ax, 'Method');
    ylim(ax, [0 26]);
    legend(ax, 'Location', 'northeast', 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8]);
    save_panel(f, name, outPdf, outEps);
end
