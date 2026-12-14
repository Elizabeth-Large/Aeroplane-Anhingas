clear;

% 2 MODES:
% mode='SHOW_ALL': 1 plot, showing all trajectories
% mode='SHOW_4': 4 plots in grid, showing our fitted trajectories

MODES = ["SHOW_ALL", "SHOW_4"];

for MODE = MODES
    % sf: our 'fitted' trajectory scale factor (both x and y)
    % W: screen width constant (axes view x and y limits)
    
    % idx, W, s0, theta0, D, sf, start_x, start_y, T_max
    param_combs = [
         2, 4.50, -0.2, 0.46, 182,  0,   0;
         7, 2.60,    0, 0.38, 207, 45,  10;
        14, 0.34,  0.3, 0.44, 143,  0, -20;
        16, 0.90,  0.4, 0.04, 369,  0,   0;
    ];
    
    x_lim = [-40, 1400];
    y_lim = [-650, 300];
    
    T_max = 9;
    
    s0_mean_window = 10; % average speed from first N frames
    
    data = jsondecode(fileread('Q6 Vision/final.json'));
    flight_names = fieldnames(data);
    num_flights = length(flight_names);
    
    % Calc average speeds for each flight path
    v_avg = zeros(num_flights, 1);
    for idx = 1:length(flight_names)
        fd = data.(flight_names{idx}); % flight data
        % calculate starting speed from mean of first N points
        v_avg(idx) = mean(vecnorm(diff(fd(1:s0_mean_window,2:3)), 2, 2) ...
            ./ diff(fd(1:s0_mean_window,1)));
    end
    
    % Colormap ranges to 200 (not 255) to avoid yellow shades
    cmap = parula(256);
    c_idx = round(rescale(v_avg) * 200) + 1;
    
    % Combine figures
    figure;
    tl = tiledlayout('flow', 'TileSpacing', 'compact', 'Padding', 'compact');
    
    for param_comb_idx = 1:size(param_combs, 1)
        ax = nexttile;
    
        match_idx = param_combs(param_comb_idx, 1);
        s0 =        param_combs(param_comb_idx, 2);
        theta0 =    param_combs(param_comb_idx, 3);
        D =         param_combs(param_comb_idx, 4);
        sf =        param_combs(param_comb_idx, 5);
        start_x =   param_combs(param_comb_idx, 6);
        start_y =   param_combs(param_comb_idx, 7);
        
        for idx = 1:num_flights
            fd = data.(flight_names{idx}); % flight data
        
            % 'sgolay' smoother chosen as it maintains peaks well
            fd(:,2:3) = smoothdata(fd(:,2:3), 'sgolay', 8);
        
            fd(:,:) = fd(:,:) - fd(1,:);
        
            if idx == match_idx && strcmp(MODE, 'SHOW_4')
                line_style = ':';
                alpha = 1;
                lw = 1.5;
                col = 'r';
                label = 'Real flight trajectory';
    
                h = plot(-fd(:,2), -fd(:,3), line_style, 'Color', col, 'LineWidth', lw, 'DisplayName', label);
                h.Color(4) = alpha;
            elseif strcmp(MODE, 'SHOW_ALL')
                line_style = '-';
                lw = 1.3;
                col = cmap(c_idx(idx), :);
    
                alpha = 1.0;
    
                h = plot(-fd(:,2), -fd(:,3), line_style, 'Color', col, 'LineWidth', lw, 'HandleVisibility', 'off');
                h.Color(4) = alpha;
            end
            
            hold on;
        end
        
        % axis equal;
        set(ax, 'DataAspectRatio', [1, 1, 1], 'XLim', x_lim, 'YLim', y_lim);
    
        grid on;
        
        % Color bar
        colormap(cmap(1:201, :));
        clim([min(v_avg) max(v_avg)]);
    
        if strcmp(MODE, 'SHOW_4')
            xys = get_path(s0, theta0*pi, D, T_max);
            xys(:,1:2) = xys(:,1:2) * sf;
            plot(xys(:,1)+start_x, xys(:,2)+start_y, 'k-', 'LineWidth', 1.3, 'DisplayName', 'Model (guess)');
        
            grid on;
            title(sprintf('Flight "%s": s0=%g, theta0=%g, D=%g, \n sf=%g, start\\_x=%g, start\\_y=%g', ...
                           flight_names{match_idx}, s0, theta0, D, sf, start_x, start_y), ...
                           'FontWeight', 'normal');
    
            legend;
        else
            xlabel('x');
            ylabel('y');
    
            plot(0, 0, 'ro', 'DisplayName', 'Start Point', 'MarkerSize', 6, 'MarkerFaceColor', 'r');
            legend;
    
            break;
        end
    end
    
    if strcmp(MODE, 'SHOW_ALL')
        c = colorbar(ax);
        c.Layout.Tile = 'east';
        c.Label.String = 'launch speed (pixels per second)';
    
        title(tl, 'All paper aeroplane plots (sgolay smoothing applied)', 'FontWeight', 'bold');
    else
        title(tl, 'Paper aeroplane plots vs model (hand-fitted)', 'FontWeight', 'bold');
    end
end

function xys = get_path(s0, theta0, D, T_max)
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
 
    % opts = odeset('RelTol', 1e-13, 'AbsTol', 1e-13);
    [~, states] = ode45(@(t,state) F(t, state, consts), [0, T_max], state_0);
    
    xys = states(:,1:2);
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
