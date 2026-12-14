%% Vector field
for D=0:4

    eq_point = [atan(-D), sqrt(cos(atan(-D)))];    

    f = @(t,U) [-sin(U(2))-D*U(1)^2; (U(1)^2-cos(U(2)))/U(1)];

    % % plot the vector field for s=[0,pi], theta=[-pi,pi]
    % s = linspace(0, pi, 20);       
    % theta = linspace(-pi, pi, 40);
    
    % plot the vector field near the equilibrium point
    s = linspace(eq_point(2)-0.5, eq_point(2)+0.5, 20);       
    theta = linspace(eq_point(1)-0.5, eq_point(1)+0.5, 20);

    [S,Theta] = meshgrid(s,theta);

    u = zeros(size(S));
    v = zeros(size(S));

    t=0;

    for i=1:20
        DU = [0, -cos(Theta(i))];
        u(i) = DU(1);
        v(i) = DU(2);
    end
    for i = 21:numel(S)
        DU = f(t,[S(i); Theta(i)]);
        u(i) = DU(1);
        v(i) = DU(2);
    end

    L = sqrt(u.^2 + v.^2); 
    u_norm = u./L; 
    v_norm = v./L;

    figure(D+1)
    quiver(Theta, S ,v_norm, u_norm, 0.3, 'LineWidth', 1.5); figure(gcf); hold on;
    plot(atan(-D), sqrt(cos(atan(-D))), '.', 'Color', 'k', 'MarkerSize', 18 )
    xlabel('\theta')
    ylabel('s')
    legend('Vector Field', 'Equilibrium Point')
    fontsize(20, "points")
    axis tight equal;
end

%% Classifying equilibrium points
D_lst=0:0.01:4;

for i = 1:length(D_lst)
    counter=0;
    D=D_lst(i);    
    theta0 = atan(-D);       % equilibrium points
    s0 = 1/(1+D^2)^(1/4); 

    J = [sin(theta0)/s0, 1+(1/s0^2)*cos(theta0); -cos(theta0), -2*D*s0];  % Jacobian matrix
    evals = eig(J);
    a1 = evals(1);
    a2 = evals(2);
    if imag(a1)==0
        counter = counter+1;
    end
    if imag(a2)==0 
        counter = counter+1;
    end
    counters(i)=counter;  % number of real eigenvalues for each D
end

disc = @(D) 1./(1+D.^2).*((3.*D.*(D.^2+1).^(1/4)).^2 - 4.*(D.^2+1).^(1/2).*(2.*D.^2+2)); % Jacobian discriminant
plot(D_lst, disc(D_lst)); hold on;
plot(D_lst, counters); 
