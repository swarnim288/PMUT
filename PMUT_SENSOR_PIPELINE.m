%% CNF_PMUT_pipeline.m
% Complete pipeline: simulate, process, build dataset, train transformer.
% Requires MATLAB R2021b+ for transformerEncoderLayer (if missing, see fallback notes).

clear; close all; rng(0);

%% -----------------------------
% 0) User parameters & material presets
%% -----------------------------
fs = 2000;           % envelope sampling rate (Hz)
T = 20;              % duration (s)
t = 0:1/fs:T-1/fs;
numSamples = 400;    % total dataset size (even)
trainRatio = 0.7;

% PMUT material presets (simple effective parameters for envelope model)
% You can change these to simulate CNF vs AlN behavior
materials.CNF.rho = 1500;    % kg/m^3
materials.CNF.E   = 10e9;    % Pa (approx)
materials.CNF.d33 = 5e-12;   % C/N -> 5 pC/N

materials.AlN.rho = 3300;
materials.AlN.E   = 300e9;
materials.AlN.d33 = 6e-12;   % approximate

% Choose material for this run:
MAT = materials.CNF;

% PMUT impulse response parameters (modeling amplitude dynamics of sensor)
% We approximate the PMUT amplitude response to pulses as a decaying kernel:
tau = 0.05; % decay time (s) - longer => more smoothing (tune per material)
h_len = round(0.3*fs); % length of impulse response in samples
h_t = (0:h_len-1)/fs;
h = exp(-h_t/tau);      % simple exponential decay kernel
h = h / sum(h);         % normalize (so peak gain controllable)

% transduction gain (V per unit envelope amplitude), scale with d33, E roughly
gain_base = 1e3; % base gain for a normalized membrane model
gain = gain_base * (MAT.d33 / 5e-12); % scale by d33 ratio

%% -----------------------------
% 1) Physiological signal generation functions
%% -----------------------------
% We'll create two classes:
% Class 1: Normal heartbeat (regular interval with small jitter)
% Class 2: Arrhythmia (missed beat, extra beat, variable amplitude)

makeHeartbeat = @(fs, T, hr_bpm, jitter, pulse_width) ...
    generateHeartbeatEnvelope(fs, T, hr_bpm, jitter, pulse_width);

%% -----------------------------
% 2) Dataset generation
%% -----------------------------
numEach = numSamples/2;
SPECT_ROWS = 64; % spectral bins to keep (numFreqBins)
spect_win = 128; spect_overlap = 96; nfft = 256;

X = cell(numSamples,1); % sequences for training
Y = categorical(zeros(numSamples,1));

idx = 1;
fprintf('Generating dataset (%d samples)...\n', numSamples);
for i = 1:numEach
    % ---- Normal
    env = makeHeartbeat(fs, T, 60 + 5*randn*0.1, 0.02, 0.08); % baseline 60 bpm
    % PMUT sensor response (convolution with impulse response)
    v = conv(env, h, 'same') * gain;
    % Add noise
    v = v + 0.02*randn(size(v)); % additive white noise
    % motion artifact occasional
    if rand < 0.2
        mov = 0.2 * sin(2*pi*(0.3+0.2*rand)*t) .* exp(-((t-5)/(1+3*rand)).^2);
        v = v + mov;
    end
    % envelope detection (simulating front-end demodulation)
    env_out = abs(hilbert(v));
    % Spectrogram (log)
    [S,F,TT,P] = spectrogram(env_out, spect_win, spect_overlap, nfft, fs);
    Slog = log10(abs(P)+1e-9);
    % Keep first SPECT_ROWS freq bins (lower freq content)
    if size(Slog,1) < SPECT_ROWS
        Slog = padarray(Slog, [SPECT_ROWS-size(Slog,1),0], 'post');
    else
        Slog = Slog(1:SPECT_ROWS, :);
    end
    % Normalize per sample
    Slog = (Slog - mean(Slog(:))) / std(Slog(:)+1e-9);
    % Convert to sequence: each column is a time token (features = numFreqBins)
    seq = Slog; % cell of columns (each is [SPECT_ROWS x 1])
    % store
    X{idx} = seq; Y(idx) = categorical(0); idx = idx+1;
    
    % ---- Arrhythmia
    env2 = makeHeartbeat(fs, T, 60 + 10*randn*0.2, 0.12, 0.08); % jitter larger
    % introduce missed / extra beat sometimes
    if rand < 0.5
        env2 = introduceArrhythmia(env2, fs);
    end
    v2 = conv(env2, h, 'same') * gain;
    v2 = v2 + 0.03*randn(size(v2));
    if rand < 0.3
        mov = 0.25 * sin(2*pi*(0.4+0.3*rand)*t) .* exp(-((t-7)/(1+4*rand)).^2);
        v2 = v2 + mov;
    end
    env_out2 = abs(hilbert(v2));
    [S2,F2,TT2,P2] = spectrogram(env_out2, spect_win, spect_overlap, nfft, fs);
    Slog2 = log10(abs(P2)+1e-9);
    if size(Slog2,1) < SPECT_ROWS
        Slog2 = padarray(Slog2, [SPECT_ROWS-size(Slog2,1),0], 'post');
    else
        Slog2 = Slog2(1:SPECT_ROWS, :);
    end
    Slog2 = (Slog2 - mean(Slog2(:))) / std(Slog2(:)+1e-9);
    seq2 = Slog2;
    X{idx} = seq2; Y(idx) = categorical(1); idx = idx+1;
end
fprintf('Dataset generation done.\n');

%% -----------------------------
% 3) Train / test split
%% -----------------------------
N = numel(X);
perm = randperm(N);
X = X(perm); Y = Y(perm);

Ntrain = round(trainRatio*N);
XTrain = X(1:Ntrain); YTrain = Y(1:Ntrain);
XTest  = X(Ntrain+1:end); YTest  = Y(Ntrain+1:end);

%% -----------------------------
% 4) Define Transformer-based network
%    (sequence input: features = SPECT_ROWS, time steps variable)
%% -----------------------------
%% ===== Robust Training Block (BiLSTM fallback if transformer missing) =====
% Ensure X is numeric matrices [freqBins x timeSteps] per cell
for i=1:numel(X)
    if iscell(X{i})
        % convert from cell-of-columns to matrix
        X{i} = cell2mat(X{i});   % now [freqBins x timeSteps]
    end
    X{i} = double(X{i});
end

% Prepare or reuse train/test split if not present
if ~exist('XTrain','var') || ~exist('YTrain','var')
    N = numel(X);
    perm = randperm(N);
    trainRatio = 0.7;
    Ntrain = round(trainRatio*N);
    XTrain = X(perm(1:Ntrain));
    YTrain = Y(perm(1:Ntrain));
    XTest  = X(perm(Ntrain+1:end));
    YTest  = Y(perm(Ntrain+1:end));
end

numFeatures = size(XTrain{1},1);   % number of freq bins
numClasses  = numel(categories(YTrain));

% Choose network: Transformer if available, otherwise BiLSTM
if exist('transformerEncoderLayer','file')
    disp('Transformer available: using transformerEncoderLayer.');
    dModel = min(64, numFeatures); % don't exceed numFeatures
    numHeads = 4;
    layers = [ ...
        sequenceInputLayer(numFeatures,'Name','seq_in','Normalization','none')
        transformerEncoderLayer(dModel,numHeads,'Name','transformerEnc')
        flattenLayer('Name','flatten')
        fullyConnectedLayer(128,'Name','fc1')
        reluLayer('Name','relu')
        dropoutLayer(0.3,'Name','drop')
        fullyConnectedLayer(numClasses,'Name','fc_out')
        softmaxLayer('Name','soft')
        classificationLayer('Name','class')];
else
    disp('Transformer not found — using BiLSTM fallback.');
    numHidden = 128;
    layers = [ ...
        sequenceInputLayer(numFeatures,'Name','seq_in')
        bilstmLayer(numHidden,'OutputMode','last','Name','bilstm')
        fullyConnectedLayer(128,'Name','fc1')
        reluLayer('Name','relu')
        dropoutLayer(0.3,'Name','drop')
        fullyConnectedLayer(numClasses,'Name','fc_out')
        softmaxLayer('Name','soft')
        classificationLayer('Name','class')];
end

% Training options (adjust for memory)
miniBatch = 16;
options = trainingOptions('adam', ...
    'MaxEpochs',18, ...
    'MiniBatchSize',miniBatch, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{XTest,YTest}, ...
    'ValidationFrequency',round(numel(XTrain)/miniBatch), ...
    'Verbose',true, ...
    'Plots','training-progress', ...
    'ExecutionEnvironment','auto');  % use 'cpu' if GPU gives memory issues
%% ===== Robust Data sanity checks & shape fixes BEFORE training (fixed) =====
% Ensure XTrain/XTest are column cell arrays
XTrain = XTrain(:);
XTest  = XTest(:);
YTrain = YTrain(:);
YTest  = YTest(:);

% Convert any cell-of-columns to numeric matrices [freqBins x timeSteps]
for i = 1:numel(XTrain)
    if iscell(XTrain{i})
        try
            XTrain{i} = cell2mat(XTrain{i});   % [freqBins x timeSteps]
        catch
            error('Failed to convert XTrain{%d} from cell-of-columns to matrix.', i);
        end
    end
    if ~isnumeric(XTrain{i})
        error('XTrain{%d} is not numeric after conversion.', i);
    end
end
for i = 1:numel(XTest)
    if iscell(XTest{i})
        try
            XTest{i} = cell2mat(XTest{i});
        catch
            error('Failed to convert XTest{%d} from cell-of-columns to matrix.', i);
        end
    end
    if ~isnumeric(XTest{i})
        error('XTest{%d} is not numeric after conversion.', i);
    end
end

% Check feature (row) dimension consistency for training
featTrain = cellfun(@(x) size(x,1), XTrain);
if any(featTrain ~= featTrain(1))
    error('Feature dimension mismatch in XTrain: rows vary. First sample rows=%d; others: %s', ...
        featTrain(1), mat2str(unique(featTrain)));
end
featDim = featTrain(1);

% Ensure every training sample has at least one time step
timeTrain = cellfun(@(x) size(x,2), XTrain);
if any(timeTrain < 1)
    error('One or more training sequences have zero time steps.');
end

% Decide target length for sequences (use max training length so we pad shorter ones)
targetLen = max(timeTrain);

% If training lengths vary, pad or truncate to targetLen
if numel(unique(timeTrain)) > 1
    fprintf('Padding/truncating training sequences to uniform length. min=%d, max=%d, target=%d\n', ...
        min(timeTrain), max(timeTrain), targetLen);
    for i = 1:numel(XTrain)
        cur = XTrain{i};
        curLen = size(cur,2);
        if curLen < targetLen
            % pad with zeros on right
            XTrain{i}(:,curLen+1:targetLen) = 0;
        elseif curLen > targetLen
            % truncate extra columns
            XTrain{i} = cur(:,1:targetLen);
        end
    end
else
    fprintf('All training sequences already have uniform length = %d\n', targetLen);
end

% Now enforce same length on test set (if non-empty). Pad/truncate to targetLen.
if ~isempty(XTest)
    timeTest = cellfun(@(x) size(x,2), XTest);
    if any(timeTest < 1)
        error('One or more test sequences have zero time steps.');
    end
    if numel(unique(timeTest)) > 1 || any(timeTest ~= targetLen)
        fprintf('Padding/truncating test sequences to match training target length=%d\n', targetLen);
        for i = 1:numel(XTest)
            cur = XTest{i};
            curLen = size(cur,2);
            if curLen < targetLen
                cur(:,curLen+1:targetLen) = 0;
                XTest{i} = cur;
            elseif curLen > targetLen
                XTest{i} = cur(:,1:targetLen);
            end
        end
    else
        fprintf('All test sequences already have length = %d\n', targetLen);
    end
else
    fprintf('Warning: XTest is empty. Proceeding without validation set.\n');
end

% Ensure labels are categorical and sizes match
if ~isa(YTrain,'categorical'), YTrain = categorical(YTrain); end
if ~isa(YTest,'categorical'),  YTest  = categorical(YTest);  end

if numel(YTrain) ~= numel(XTrain)
    error('Number of training labels (%d) does not match number of training sequences (%d).', numel(YTrain), numel(XTrain));
end
if ~isempty(XTest) && numel(YTest) ~= numel(XTest)
    error('Number of test labels (%d) does not match number of test sequences (%d).', numel(YTest), numel(XTest));
end

% Final quick-shape printout for debugging
fprintf('Training sequences: %d samples, featureDim=%d, timeLen=%d\n', numel(XTrain), featDim, targetLen);
if ~isempty(XTest)
    fprintf('Test sequences: %d samples, featureDim=%d, timeLen=%d\n', numel(XTest), featDim, targetLen);
end

% Train
fprintf('Training network...\n');
net = trainNetwork(XTrain, YTrain, layers, options);
fprintf('Training finished.\n');

% Evaluate
YPred = classify(net, XTest, 'MiniBatchSize', miniBatch);
acc = mean(YPred == YTest);
fprintf('Test accuracy: %.2f%%\n', acc*100);

% Confusion matrix
figure; confusionchart(YTest, YPred);
title(sprintf('Confusion matrix — Acc = %.2f%%', acc*100));


%% -----------------------------
% 5) Training options
%% -----------------------------
miniBatch = 16;
options = trainingOptions('adam', ...
    'MaxEpochs',18, ...
    'MiniBatchSize',miniBatch, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{XTest,YTest}, ...
    'ValidationFrequency',round(numel(XTrain)/miniBatch), ...
    'Verbose',true, ...
    'Plots','training-progress', ...
    'ExecutionEnvironment','auto');

%% -----------------------------
% 6) Train network
%% -----------------------------
fprintf('Starting training...\n');
net = trainNetwork(XTrain, YTrain, lgraph, options);
fprintf('Training finished.\n');

%% -----------------------------
% 7) Evaluate on test set
%% -----------------------------
YPred = classify(net, XTest, 'MiniBatchSize', miniBatch);
acc = mean(YPred == YTest);
fprintf('Test accuracy: %.2f%%\n', acc*100);

% Confusion matrix
figure;
cm = confusionchart(YTest, YPred);
cm.Title = sprintf('Confusion Matrix (Acc = %.2f%%)', acc*100);

%% -----------------------------
% 8) Visualize examples
%% -----------------------------
% pick a random test sample and plot envelope + spectrogram and predicted label
k = randi(numel(XTest));
Smat = cell2mat(XTest{k}); % [freq x time]
figure;
subplot(2,1,1);
imagesc(Smat); axis xy; colorbar; title(sprintf('Spectrogram (sample %d)', k));
xlabel('Time bins'); ylabel('Freq bins');
subplot(2,1,2);
plot(t, conv(abs(hilbert(conv(generateHeartbeat(fs,T,60,0.02,0.08),h,'same'))),1,'same'));
title('Example envelope (synthetic)');

%% -----------------------------
% End of script
%% -----------------------------


%% ------------
% Helper functions (place them at end of file or in separate files)
%% ------------
function env = generateHeartbeatEnvelope(fs, T, hr_bpm, jitter, pulse_width)
    % Generate a pulse-train envelope for heartbeat
    % hr_bpm: center heart rate in beats per minute
    % jitter: fractional jitter in beat timing
    % pulse_width: pulse "sigma" in seconds controlling pulse sharpness
    t = 0:1/fs:T-1/fs;
    hr_hz = hr_bpm/60;
    % generate beat times with jitter
    numBeats = ceil(T*hr_hz*1.2);
    isi = 1/hr_hz;
    beatTimes = (0:(numBeats-1))*isi;
    jitterVals = isi * jitter .* randn(size(beatTimes));
    beatTimes = beatTimes + jitterVals;
    beatTimes = beatTimes(beatTimes>0 & beatTimes < T);
    % create pulses (Gaussian)
    env = zeros(size(t));
    for b = 1:length(beatTimes)
        env = env + exp(-((t - beatTimes(b))/pulse_width).^2);
    end
    env = env / max(env + 1e-12); % normalize amplitude to 1
end

function seq = introduceArrhythmia(env, fs)
    % Introduce missed beat or extras: remove or add pulses
    t = 0:1/fs:(numel(env)-1)/fs;
    % detect peaks to know beat positions
    [pks,locs] = findpeaks(env, 'MinPeakProminence',0.3);
    env2 = env;
    if isempty(locs)
        seq = env;
        return;
    end
    if rand < 0.5
        % remove one beat
        k = randi(length(locs));
        idx = max(1, locs(k)-round(0.05*fs)):min(length(env), locs(k)+round(0.05*fs));
        env2(idx) = env2(idx) .* (0.2*rand);
    else
        % insert extra beat: add Gaussian at random time between beats
        k = randi(length(locs)-1);
        addt = (locs(k)+locs(k+1))/2/fs + randn*0.02;
        env2 = env2 + exp(-((t-addt)/0.07).^2);
    end
    seq = env2 / max(env2+1e-12);
end
