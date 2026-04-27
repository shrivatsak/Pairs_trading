%                    PAIRS    TRADING     MODEL

%--------------------------------------------------------------------------
% SPLITTING DATA AND CALCULATING SPREAD VARIABLES

    data = readtable("synchronized_pair_data.csv");%Reads data from csv

% Splitting into modelling and testing data

    split_ratio = 0.75;
    split_index = floor(height(data)*split_ratio);


    modelling_data = data(1:split_index, :);
    testing_data = data(split_index+1:end, :);


% Assigning variables to the values in the data(stock prices).

    y = modelling_data.KO;         
    x = modelling_data.PEP;        


% Performing OLS (ordinary least squares) regression

    mdl = fitlm(x, y);      % y = Kx + c + e.


% Extracting the value of the HEDGE RATIO(K) and the intercept c

    c = mdl.Coefficients.Estimate(1); %intercept of the model (equates to c)
    K = mdl.Coefficients.Estimate(2); %slope of the model (equates to K)


% Extracting the residuals (e[n])

    e = mdl.Residuals.Raw;


% Calculating the p-value to check if the stock prices are suitable for
%    pairs-trading (p-value musts be <0.05)

    [h, pValue, stat, cValue] = adftest(e);
    fprintf('The Cointegration p-value is: %.4f\n', pValue);

    if pValue < 0.05
        fprintf('Result: p < 0.05. Cointegration is MATHEMATICALLY CONFIRMED.\n'); 
    else
        fprintf('Result: p >= 0.05. The spread is not stationary.\n');
    end

% setting up variables for testing data
y_test = testing_data.KO;
x_test = testing_data.PEP;

% Calculating the out-of-sample spread using the modelling parameters
% We calculate the residual manually: Spread = Actual y - Predicted y
e_test = y_test - (K .* x_test + c);
fprintf('Testing spread generated using K = %.4f and c = %.4f.\n', K, c);

% Exporting the spreads to new .csv files
writetable(table(e), 'modelling_spread.csv');
writetable(table(e_test), 'testing_spread.csv');
fprintf('Modelling and Testing spreads exported successfully.\n');



%--------------------------------------------------------------------------
% TESTING FOR MEAN REVERSION

% 1. Extract the length of your spread signal
N = length(e);

% 2. Compute the Discrete-Time Fourier Transform using FFT
% This converts your time-domain signal (daily prices) into the frequency domain.
E_omega = fft(e);

% 3. Shift the spectrum
% By default, MATLAB puts the zero-frequency (DC) component at the edges. 
% fftshift moves it to the dead center so it is easier to read.
E_shifted = fftshift(E_omega);

% 4. Calculate the Magnitude Spectrum
% The FFT outputs complex numbers. We take the absolute value to get the magnitude
% and divide by N to normalize the amplitude.
magnitude_spectrum = abs(E_shifted) / N;

% 5. Create the Frequency Axis
% This creates an x-axis ranging from -0.5 to 0.5 cycles per sample (day).
f = (-N/2 : N/2-1) * (1/N);

% 6. Plot the results
figure(1); % This tells MATLAB to open a new pop-up window for the graph
plot(f, magnitude_spectrum, 'LineWidth', 1.5, 'Color', '#0072BD');
title('Magnitude Spectrum of the Spread Signal e[n]');
xlabel('Normalized Frequency (\omega) [cycles/day]');
ylabel('|E(\omega)| Magnitude');
grid on; % Turns on the background grid for easier reading

% 7. Highlight the DC component (omega = 0) to verify mean-reversion
hold on; % Tells MATLAB to draw on top of the existing plot
[~, dc_index] = min(abs(f)); % Finds the exact center point
plot(0, magnitude_spectrum(dc_index), 'ro', 'MarkerSize', 8, 'LineWidth', 2);
hold off;

%--------------------------------------------------------------------------

%REMOVING NOISE FROM THE SPREAD USED FOR TRAINING USING A LOW PASS FILTER
spread = e_test;

% --- LTI FILTER IMPLEMENTATION ---
% Define the pole location alpha (must be 0 < alpha < 1 for stability)
% A higher alpha approaches 1, creating a heavier smoothing effect (EMA).
alpha = 0.85; 

% Numerator coefficient (b) from H(z): 1 - alpha
b = 1 - alpha;
% Denominator coefficients (a) from H(z): 1 - alpha*z^-1
a = [1, -alpha];

% Apply the Difference Equation using MATLAB's filter function
filtered_spread = filter(b, a, spread);


% --- PLOTTING ---
figure(2)
% Plot raw spread e[n] in a lighter color so it sits in the background
plot(spread, 'Color', [0.7 0.7 0.7], 'DisplayName', 'Raw Spread e_test[n]') 
hold on

% Plot the filtered state s[n] on top
plot(filtered_spread, 'b', 'LineWidth', 1.5, 'DisplayName', 'Filtered Spread s_test[n]')
hold off

title('Pairs Trading Spread: Raw vs. LTI Filtered')
xlabel('Day')
ylabel('Spread')
legend('show')
grid on

figure(3);
zplane(b, a);
title('Pole-Zero Map for Stability Validation');
grid on;

%-------------------------------------------------------------------------
% BACKTESTING
% 1. Calculate the Rolling Z-Score
window_length = 20; 

% Compute rolling mean (\mu) and rolling standard deviation (\sigma) 
mu = movmean(filtered_spread, [window_length-1, 0]);
sigma = movstd(filtered_spread, [window_length-1, 0]);

% Calculate Z-score
epsilon = 1e-8; 
Z = (filtered_spread - mu) ./ (sigma + epsilon);

% 2. Piecewise State Machine Execution
N = length(Z);% Corrected State Machine Logic
u = zeros(N, 1); 
for n = 2:N
    z = Z(n); % Use actual Z-score, not absolute
    
    if abs(z) >= 4.0
        u(n) = 0; % Breakdown halt
    elseif z >= 2.0 && z < 4.0
        u(n) = -1; % Open Short
    elseif z <= -2.0 && z > -4.0
        u(n) = 1;  % Open Long
    elseif u(n-1) == -1 && z > 0.5
        u(n) = -1; % Hold Short (hasn't crossed down to 0.5 yet)
    elseif u(n-1) == 1 && z < -0.5
        u(n) = 1;  % Hold Long (hasn't crossed up to -0.5 yet)
    else
        u(n) = 0;  % Close trade / Flat
    end
end
% 3. Compute Cumulative Equity Returns & Evaluate Risk Metrics
daily_pnl = u(1:end-1) .* diff(spread); 
daily_pnl = [0; daily_pnl]; 

cumulative_equity = cumsum(daily_pnl);

if std(daily_pnl) > 0
    annualized_sharpe = sqrt(252) * mean(daily_pnl) / std(daily_pnl);
else
    annualized_sharpe = 0;
end

running_max = cummax(cumulative_equity);
drawdown = cumulative_equity - running_max;
max_drawdown = min(drawdown);

figure(4)
subplot(3,1,1)
plot(Z, 'w', 'LineWidth', 1)
hold on
yline(4.0, 'r--', 'Breakdown Halt (4.0)');
yline(2.0, 'g--', 'Open Trade (2.0)');
yline(0.5, 'b--', 'Close Trade (0.5)');
yline(-0.5, 'b--');
yline(-2.0, 'g--');
yline(-4.0, 'r--');
hold off
title('Rolling Z-Score Z[n]')
ylabel('Z-Score')
grid on

subplot(3,1,2)
plot(u, 'm', 'LineWidth', 1.5)
title('State Machine Output u[n] (Position)')
ylim([-1.5 1.5])
yticks([-1 0 1])
yticklabels({'Short (-1)', 'Flat (0)', 'Long (1)'})
ylabel('Position')
grid on

subplot(3,1,3)
plot(cumulative_equity, 'b', 'LineWidth', 1.5)
title(sprintf('Cumulative Equity (Sharpe: %.2f, Max DD: %.2f)', annualized_sharpe, max_drawdown))
xlabel('Day')
ylabel('PnL')
grid on