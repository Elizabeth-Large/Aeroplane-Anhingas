% GENERATE CONVERGENCE PLOTS

clear;

T_max = 5; % Approx 1 period for (s < 2)

% Num steps
% N must be integer, so base dt off N
Ns = round(2.^linspace(12, 16, 25));
% ----------------------------------------

% For plotting labels only
dts = T_max ./ Ns;

% s0, D
cases = [
    2.0, 0.0;
    1.5, 0.0;
    0.5, 0.0;

    2.0, 0.2;    
    1.5, 0.2;
    0.5, 0.2;
];

% loop: --

figure;

tl = tiledlayout('flow', 'TileSpacing', 'compact', 'Padding', 'compact');

for case_idx = 1:size(cases, 1)
    ax = nexttile;

    s0 = cases(case_idx,1);
    D = cases(case_idx,2);

    % Each row: [err_s, err_theta, err_g]
    errs = zeros(length(Ns), 3);

    for i = 1:length(Ns)
        N = Ns(i);
        dt = dts(i);

        [err_s, err_theta, err_g] = get_err_rk2(s0, 0, D, T_max, N);
        errs(i,1) = err_s;
        errs(i,2) = err_theta;
        errs(i,3) = err_g;
    end

    % figure;

    pf_s = polyfit(log(dts), log(errs(:,1)), 1);
    loglog(dts, errs(:,1), 'rs-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Abs(Err_s), slope=%.2f', pf_s(1)));

    hold on;

    pf_theta = polyfit(log(dts), log(errs(:,2)), 1);
    loglog(dts, errs(:,2), 'b^-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Abs(Err_{\\theta}), slope=%.2f', pf_theta(1)));

    % g is only conserved when D=0
    if D == 0
        pf_g = polyfit(log(dts), log(errs(:,3)), 1);
        loglog(dts, errs(:,3), 'o-', 'LineWidth', 1.5, ...
            'DisplayName', sprintf('Abs(g - g_0), slope=%.2f', pf_g(1)));
    end
    
    grid on;
    legend;
    xlabel('\Delta t');
    ylabel('Error')
    title(sprintf('Convergence test: Error vs \\Deltat \n for parameters s_0=%g, D=%g', s0, D));
    set(gca, 'XDir', 'reverse');

    exps = 5:20; % We want: 2^-20, ..., 2^-5

    % Tick locations specified lowest to highest
    % Tick labels must be specified in ascending order
    set(gca, ...
        'XTick', sort(2.^(-exps)), ...
        'XTickLabel', compose('2^{%d}', sort(-exps)) ...
    );

end

function [err_s, err_theta, err_g] = get_err_rk2(s0, theta0, D, T_max, N_steps)
    consts.rho_ = 0.1;   % Air density
    consts.m_ = 20;      % Mass of glider
    consts.g_ = 20;      % Acceleration due to gravity
    consts.S_ = 10;      % Surface area of wings

    consts.C_L_ = 1;     % Lift coefficient
    consts.D = D;        % Drag to lift ratio
                         % Drag coefficient
    consts.C_D_ = consts.D * consts.C_L_;
 
    consts.v_star = sqrt((2*consts.m_*consts.g_)/(consts.rho_*consts.S_*consts.C_L_));
 
    state_0 = [
        0;          % x0        (measured in multiples of v*^2/g)
        0;          % y0        (measured in multiples of v*^2/g)
        s0;         % s0        (measured in multiples of v*)
        theta0;     % theta0
    ];
    g0 = calculate_g(theta0, s0);

    % Reference solution
    opts = odeset('RelTol', 1e-13, 'AbsTol', 1e-13);
    [~, states_ref] = ode45(@(t,state) F(t, state, consts), [0, T_max], state_0, opts);

    s_ref = states_ref(end,3);
    theta_ref = states_ref(end,4);

    % RK2 solution for N steps
    final_state_rk2 = rk2_solve(@(t,state) F(t, state, consts), state_0, T_max, N_steps);

    s_rk2 = final_state_rk2(3);
    theta_rk2 = final_state_rk2(4);
    g_rk2 = calculate_g(theta_rk2, s_rk2);

    % Absolute difference between RK2 solution and reference solution
    err_s = abs(s_rk2 - s_ref);
    err_theta = abs(theta_rk2 - theta_ref);
    err_g = abs(g0 - g_rk2);
end

function g = calculate_g(theta, s)
    g = s.^3/3 - s.*cos(theta);
end

function state_slope = F(~, state, c)
    s = state(3,:);
    theta = state(4,:);

    state_slope = [
        s*cos(theta);           % dx/dt
        s*sin(theta);           % dy/dt
        -sin(theta)-c.D*s^2;    % ds/dt
        (s^2-cos(theta))/s      % dtheta/dt
    ];
end

% RK2 solver implemented from Lecture 5 notes
% (Chapter 5.4.1, Example 5.7)
% Our implementation ignores t (autonomous system)
function u = rk2_solve(f, u0, T, N)
    % f must take parameters: f(t, u)

    dt = T/N; % N steps between [0, T]
    u = u0;

    for n = 1:N
        f_val = f(0, u + (dt/2)*f(0, u));
        u = u + dt * f_val;
    end
end
