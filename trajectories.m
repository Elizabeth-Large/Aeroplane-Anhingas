% PLOT TRAJECTORIES

clear;

% ----- For our "original" constants: -----
consts.rho_ = 0.1;   % Air density
consts.m_ = 20;      % Mass of glider
consts.g_ = 20;      % Acceleration due to gravity
consts.S_ = 10;      % Surface area of wings
consts.C_L_ = 1;    % Lift coefficient
consts.C_D_ = 0;    % Drag coefficient
% -----

% Drag to lift ratio (0)
consts.D = consts.C_D_ / consts.C_L_;

% Cruising speed when theta=0
consts.v_star = sqrt((2*consts.m_*consts.g_)/(consts.rho_*consts.S_*consts.C_L_));

% x (measured in multiples of v*^2/g)
% y (measured in multiples of v*^2/g)
% s (measured in multiples of v*)
% t (measured in multiples of v*/g)

t_max = 8 / (consts.v_star/consts.g_); % convert to new units
points = round(t_max * 100);
t_span = linspace(0, t_max, points);

theta_eq = atan(-consts.D);
s_eq = (consts.D^2 + 1)^(-1/4);

figure;

polarplot(theta_eq, s_eq, 'kx', 'LineWidth', 1.2, 'DisplayName', sprintf('Equilibrium Point for D=%g', consts.D));
hold on;

% 1.9
s0 = [linspace(s_eq, 2, 15), sqrt(3)+0.001];

blue_done = false;
red_done = false;

for i=1:length(s0)

    state_0 = [
        0;  % x0
        0;  % y0
        s0(i); % s0
        0; % theta0
    ];

    opts = odeset('Events', @loop_event);
    [t, states] = ode45(@(t,state) F(t, state, consts), t_span, state_0, opts);

    s = states(:,3);
    theta = mod(states(:,4), 2*pi);

    g = calculate_g(theta(1), s(1));

    if i==length(s0)
        line = 'k--';
        name = 'g = 0 (separatrix line)';
        show = true;
    elseif g > 0
        line = 'r-';
        name = 'g > 0 (loop-the-loop)';
        if red_done
            show = false;
        else
            red_done = true;
            show = true;
        end
    else
        line = 'b-';
        name = 'g < 0 (phugoid)';
        if blue_done
            show = false;
        else
            blue_done = true;
            show = true;
        end
    end
    
    if show
        polarplot(theta, s, line, 'LineWidth', 1.2, 'DisplayName', name);
    else
        polarplot(theta, s, line, 'LineWidth', 1.2, 'HandleVisibility', 'off');
    end
end

n_eq_points = 10000;
eq_D_range = 1000;
d_vals = linspace(0, eq_D_range, n_eq_points);
theta_eq = atan(-d_vals);
s_eq = (d_vals.^2 + 1).^(-1/4);
polarplot(theta_eq, s_eq, 'k--', 'LineWidth', 0.5, 'DisplayName', 'Equilibrium points for all D');

ax = gca;
ax.RAxis.Label.String = 's';
ax.ThetaAxis.Label.String = '\theta';
legend(ax, 'Location', 'south');
title("Polar plot of s against theta for varied s_0");

exportgraphics(gcf, 'Figure_2_types_motion.png', 'Resolution', 600);

function g = calculate_g(theta, s)
    g = s.^3/3 - s.*cos(theta);
end

function state_slope = F(~, state, c)
    x = state(1,:);
    y = state(2,:);
    s = state(3,:);
    theta = state(4,:);
    
    state_slope = [
        s*cos(theta); % dx/dt
        s*sin(theta); % dy/dt
        -sin(theta)-c.D*s^2; % ds/dt
        (s^2-cos(theta))/s % dtheta/dt
    ];
end

function [value, isterminal, direction] = loop_event(~, state)
    % Quantities that ode45 watches (triggers when value=0, but excludes first loop)
    value = [state(4); state(4) - 2*pi];
    
    % I.e., 'yes', we should stop integration 
    % (as opposed to just recording the time event)
    isterminal = [1; 1]; 
    
    % Only when `value` is increasing does it count (-1 means decreasing, 0 means both)
    direction = [1; 1];
end