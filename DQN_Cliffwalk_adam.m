%% ============================================================
% DQN for Cliff Walking
%
% network structure
%       2 -> 64 -> 64 -> 4
%
% actions
%       1 = Up
%       2 = Down
%       3 = Left
%       4 = Right
%
% Cliff Walking:
%
% . . . . . . . . . . . .
% . . . . . . . . . . . .
% . . . . . . . . . . . .
% S C C C C C C C C C C G
%
%% ============================================================

clear;
clc;
close all;

rng(1); % random seed

%% ============================================================
% 1.环境参数
%% ============================================================

nRow = 4;
nCol = 12;

nActions = 4; % numbers of action

startState = rc2state(4,1,nCol); % Transform the coordinates into state numbers, start state
goalState  = rc2state(4,12,nCol); % Transform the coordinates into state numbers, goal state

%% ============================================================
% 2. DQN parameters
%% ============================================================

numEpisodes = 10000; % max Episodes

maxSteps = 500; % max numbers of step in one Episode

gamma = 0.99; % Discount factor

learningRate = 1e-3;  % Learning rate

% epsilon-greedy
epsilonStart = 1.0;   % begining epsilon
epsilonMin   = 0.05;  % min epsilon
epsilonDecay = 0.995; % 衰减

% Replay Buffer
bufferSize = 5000; % The size of the experience pool

batchSize = 64;    % the size of mini-batch

% The first 500 "experiences" are only stored and not been used in training
warmupSize = 500;

% 目标网络更新周期
targetUpdateFreq = 200;  % Update the target network every 200 interactions

% gradient limitation
gradientClip = 10; % 

%% ============================================================
% 3. network structure
%% ============================================================

inputDim = 2;  % input layer ,numbers of state ,2, x and y
 
hidden1 = 32; % The number of nodes in the hidden layer 1
hidden2 = 32; % The number of nodes in the hidden layer 2

outputDim = 4; % output layer Q(s, u), Q(s, d), Q(s,l), Q(s,r),
               % because of 4 actions

%% ============================================================
% 4. initilize on-line network
%% ============================================================

onlineNet = initNetwork( ... % function. based on network parameters
    inputDim,...
    hidden1,...
    hidden2,...
    outputDim);

%% ============================================================
% 5. initilize target-network
%% ============================================================

targetNet = onlineNet; % The target network has the same structure as the online network

%% ============================================================
% 6. initilize Adam
%% ============================================================

adam = initAdam(onlineNet); 

%% ============================================================
% 7. initilize Relay Buffer %%%%
%% ============================================================

buffer = initBuffer( ...
    bufferSize,...
    inputDim);

%% ============================================================
% 8. Save the training results
%% ============================================================

episodeReward = zeros(numEpisodes,1); % The cumulative rewards for each Episode during training

episodeSteps = zeros(numEpisodes,1); % The number of steps in each Episode during training

episodeCliff = zeros(numEpisodes,1); % The number of times one falls off the cliff in each Episode during training

episodeLoss = nan(numEpisodes,1); % The loss in each Episode during training

learnStep = 0;

%% ============================================================
% 9. DQN training
%% ============================================================

for episode = 1:numEpisodes

    %% epsilon Attenuation

    epsilon = max( ...
        epsilonMin,...
        epsilonStart*epsilonDecay^(episode-1));

    %% Start from the start state 

    state = startState;

    totalReward = 0;  % Initialize the cumulative rewards for the current Episode, 0.
 
    cliffCount = 0; % Initialize The number of times one falls off the clif for the current Episode, 0.

    lossSum = 0; % The cumulative rewards for the current Episode
    lossNum = 0; % The quantity involved in the loss calculation in this batch

    %% the current Episode

    for step = 1:maxSteps

        %% ----------------------------------------------------
        % 9.1 State encoding %%%%%%%
        %% -----------------------------------------------------

        x = encodeState( ...
            state,...
            nRow,...
            nCol);

        %% ----------------------------------------------------
        % 9.2 在线网络计算Q便
        %% -----------------------------------------------------

        Q = forwardNet( ...  % function. Calculate Q(s,a) using the current parameters of the online network.
            onlineNet,...    % Prediction, forward computing of neural networks
            x);

        %% ----------------------------------------------------
        % 9.3 epsilon-greedy. Explore - Utilize, select actions
        %% -----------------------------------------------------

        if rand < epsilon

            % Exploration
            action = randi(nActions);

        else

            % Exploitation
            action = argmaxRandom(Q);

        end

        %% ----------------------------------------------------
        % 9.4 Interact with the environment
        %% -----------------------------------------------------

        [nextState,...           % Based on the current state, the selected action, starting position, ending position, 
         reward,...              % obtain the next state, instantaneous reward, and other special positions
         done,...
         hitCliff] = ...
            cliffStep( ...
                state,...
                action,...
                nRow,...
                nCol,...
                startState,...
                goalState);

        %% NEXT State encoding

        nextX = encodeState( ...
            nextState,...
            nRow,...
            nCol);

        %% Cumulative rewards and cumulative number of drops

        totalReward = ...
            totalReward + reward;

        cliffCount = ...
            cliffCount + hitCliff;

        %% ----------------------------------------------------
        % 9.5 save "experience"
        %
        % e = (s,a,r,s',done)
        %% -----------------------------------------------------

        buffer = addBuffer( ...  % Return the number of experiences in the current experience pool
            buffer,... 
            x,...
            action,...
            reward,...
            nextX,...
            done);

        %% ----------------------------------------------------
        % 9.6 If there is enough experience in the experience pool, start training
        %% -----------------------------------------------------

        if buffer.count >= max( ...
                warmupSize,...
                batchSize)

            %% Random sampling is carried out in the experience pool 
            %% to obtain the mini-batch

            batch = sampleBuffer( ...
                buffer,...
                batchSize);

            %% ------------------------------------------------
            % 9.7 The experience in mini-batch is used for 
            %     forward computing in an online network
            %% -------------------------------------------------

            [Qall,cache] = ...
                forwardNet( ...
                    onlineNet,...
                    batch.states);

            %% Predict the Q value of each experience using an online network

            index = sub2ind( ...
                size(Qall),...
                batch.actions,...
                1:batchSize);

            Qpred = Qall(index);

            %% ------------------------------------------------
            % 9.8 Use the target network to predict the Q 
            %     value of the next state in each experience
            %% -------------------------------------------------

            Qnext = forwardNet( ...
                targetNet,...
                batch.nextStates);

            maxNextQ = max( ...
                Qnext,...
                [],...
                1);

            %% ------------------------------------------------
            % 9.9 DQN TD Target
            %
            % y = r + gamma(1-d) max Q_target(s',a')
            %% -------------------------------------------------

            target = ...
                batch.rewards ...
                + gamma .* ...
                (1-batch.dones) .* ...
                maxNextQ;

            %% ------------------------------------------------
            % 9.10 TD error 
            %% -------------------------------------------------

            tdError = ...
                Qpred - target;

            %% ------------------------------------------------
            % 9.11 MSE Loss
            %% -------------------------------------------------

            loss = mean( ...
                tdError.^2);

            lossSum = ...
                lossSum + loss;

            lossNum = ...
                lossNum + 1;

            %% ------------------------------------------------
            % 9.12 Calculate the gradient
            %% -------------------------------------------------

            dQ = zeros( ...
                size(Qall));

            dQ(index) = ...
                2/batchSize ...
                .* tdError;

            %% ------------------------------------------------
            % 9.13 Neural network backpropagation
            %% -------------------------------------------------

            gradients = backwardNet( ...
                onlineNet,...
                cache,...
                dQ);

            %% ------------------------------------------------
            % 9.14 gradient limitation
            %% -------------------------------------------------

            gradients = clipGradient( ...
                gradients,...
                gradientClip);

            %% ------------------------------------------------
            % 9.15 Adam updates on-line network parameters
            %% -------------------------------------------------

            [onlineNet,adam] = ...
                adamUpdate( ...
                    onlineNet,...
                    gradients,...
                    adam,...
                    learningRate,...
                    0.9,...
                    0.999,...
                    1e-8);

            learnStep = ...
                learnStep + 1; % After completing all the experiences in the batch of China, 
                               % the number of learning opportunities will increase by 1

            %% ------------------------------------------------
            % 9.16 update Target Network
            %
            % theta_target <- theta_online
            %% -------------------------------------------------

            if mod( ...
                    learnStep,...
                    targetUpdateFreq) == 0

                targetNet = onlineNet;

            end

        end

        %% ----------------------------------------------------
        % 9.17 After completing all the experiences in a batch, 
        %      update the status and Start the Next Interaction
        %% -----------------------------------------------------

        state = nextState;

        %% if arrive Goal

        if done
            break;
        end

    end % end this interaction

    %% save Episode data

    episodeReward(episode) = ...
        totalReward;

    episodeSteps(episode) = ...
        step;

    episodeCliff(episode) = ...
        cliffCount;

    if lossNum > 0

        episodeLoss(episode) = ...
            lossSum/lossNum;

    end

    %% display the training information

    if mod(episode,100) == 0   %The training information is displayed once every 100 episodes

        k0 = max(1,episode-99);

        fprintf(...
        ['Episode=%4d  epsilon=%.3f  ' ...
         'MeanReward=%8.2f  ' ...
         'MeanSteps=%6.2f  ' ...
         'MeanCliff=%5.2f\n'],...
        episode,...
        epsilon,...
        mean(episodeReward(k0:episode)),...
        mean(episodeSteps(k0:episode)),...
        mean(episodeCliff(k0:episode)));

    end

end

fprintf('\nDQN training finished.\n');

%% ============================================================
% 10. Display strategy
%% ============================================================

fprintf('\nGreedy Policy:\n\n');

printPolicy( ...
    onlineNet,...
    nRow,...
    nCol,...
    startState,...
    goalState);

%% ============================================================
% 11. The ultimate greedy strategy
%% ============================================================

[path,...
 testReward,...
 testCliff,...
 success] = ...
    testPolicy( ...
        onlineNet,...
        nRow,...
        nCol,...
        startState,...
        goalState,...
        100);

fprintf('\nTest result:\n');

fprintf( ...
    'Reward = %.1f\n',...
    testReward);

fprintf( ...
    'Cliff falls = %d\n',...
    testCliff);

if success

    fprintf('Goal reached.\n');

else

    fprintf('Goal NOT reached.\n');

end

%% ============================================================
% 12. display path
%% ============================================================

fprintf('\nPath:\n');

for i = 1:length(path)

    [r,c] = ...
        state2rc( ...
            path(i),...
            nCol);

    fprintf('(%d,%d)',r,c);

    if i < length(path)

        fprintf(' -> ');

    end

end

fprintf('\n');

%% ============================================================
% 13. training curve - Reward 
%% ============================================================

figure;

plot(episodeReward);

hold on;

plot( ...
    movmean(episodeReward,50),...
    'LineWidth',2);

xlabel('Episode');

ylabel('Return');

title('DQN Cliff Walking');

legend( ...
    'Episode Return',...
    'Moving Average');

grid on;

%% ============================================================
% 14. training-Episode steps
%% ============================================================

figure;

plot( ...
    movmean(episodeSteps,50),...
    'LineWidth',2);

xlabel('Episode');

ylabel('Steps');

title('Steps per Episode');

grid on;

%% ============================================================
% 15. training - The number of times one has fallen to the cliff
%% ============================================================

figure;

plot( ...
    movmean(episodeCliff,50),...
    'LineWidth',2);

xlabel('Episode');

ylabel('Cliff Falls');

title('Cliff Falls');

grid on;

%% ============================================================
% 16. Loss 
%% ============================================================

valid = ~isnan(episodeLoss);

figure;

plot( ...
    find(valid),...
    episodeLoss(valid));

xlabel('Episode');

ylabel('Loss');

title('DQN Loss');

grid on;

%% ============================================================
% 17. Draw the path
%% ============================================================

drawPath( ...
    path,...
    nRow,...
    nCol);

%% ============================================================
%                  functions
%% ============================================================


%% ============================================================
% initilize network
%% ============================================================

function net = initNetwork( ...
    inputDim,...
    h1,...
    h2,...
    outputDim)

% He initialization

net.W1 = ...
    randn(h1,inputDim) ...
    *sqrt(2/inputDim);

net.b1 = ...
    zeros(h1,1);


net.W2 = ...
    randn(h2,h1) ...
    *sqrt(2/h1);

net.b2 = ...
    zeros(h2,1);


net.W3 = ...
    randn(outputDim,h2) ...
    *sqrt(2/h2);

net.b3 = ...
    zeros(outputDim,1);

end


%% ============================================================
% Neural network forward computing, prediction
%% ============================================================

function [Q,cache] = ...
    forwardNet(net,X)

%% hidden layer 1

Z1 = bsxfun( ...
    @plus,...
    net.W1*X,...
    net.b1);

H1 = max(0,Z1);


%% hidden layer 2

Z2 = bsxfun( ...
    @plus,...
    net.W2*H1,...
    net.b2);

H2 = max(0,Z2);


%% outpu layer

Q = bsxfun( ...
    @plus,...
    net.W3*H2,...
    net.b3);


%% 

if nargout > 1

    cache.X = X;

    cache.Z1 = Z1;

    cache.H1 = H1;

    cache.Z2 = Z2;

    cache.H2 = H2;

end

end


%% ============================================================
% Backward computing of neural networks
%% ============================================================

function grad = ...
    backwardNet( ...
        net,...
        cache,...
        dQ)

%% output layer

grad.W3 = ...
    dQ*cache.H2';

grad.b3 = ...
    sum(dQ,2);


%% hidden layer 2

dH2 = ...
    net.W3'*dQ;

dZ2 = ...
    dH2.*(cache.Z2>0);


grad.W2 = ...
    dZ2*cache.H1';

grad.b2 = ...
    sum(dZ2,2);


%% hidden layer 2

dH1 = ...
    net.W2'*dZ2;

dZ1 = ...
    dH1.*(cache.Z1>0);


grad.W1 = ...
    dZ1*cache.X';

grad.b1 = ...
    sum(dZ1,2);

end


%% ============================================================
% initilize Adam
%% ============================================================

function adam = initAdam(net)

names = fieldnames(net);

for i = 1:length(names)

    name = names{i};

    adam.m.(name) = ...
        zeros(size(net.(name)));

    adam.v.(name) = ...
        zeros(size(net.(name)));

end

adam.t = 0;

end


%% ============================================================
% Adam update 
%% ============================================================

function [net,adam] = ...
    adamUpdate( ...
        net,...
        grad,...
        adam,...
        lr,...
        beta1,...
        beta2,...
        epsAdam)

adam.t = ...
    adam.t + 1;


names = fieldnames(net);


for i = 1:length(names)

    name = names{i};

    g = grad.(name);


    adam.m.(name) = ...
        beta1*adam.m.(name) ...
        +(1-beta1)*g;


    adam.v.(name) = ...
        beta2*adam.v.(name) ...
        +(1-beta2)*(g.^2);


    mHat = ...
        adam.m.(name) ...
        /(1-beta1^adam.t);


    vHat = ...
        adam.v.(name) ...
        /(1-beta2^adam.t);


    net.(name) = ...
        net.(name) ...
        -lr*mHat./ ...
        (sqrt(vHat)+epsAdam);

end

end


%% ============================================================
%  gradient limitation
%% ============================================================

function grad = ...
    clipGradient( ...
        grad,...
        maxNorm)

names = fieldnames(grad);

norm2 = 0;


for i = 1:length(names)

    g = grad.(names{i});

    norm2 = ...
        norm2 + ...
        sum(g(:).^2);

end


totalNorm = sqrt(norm2);


if totalNorm > maxNorm

    scale = ...
        maxNorm/(totalNorm+1e-12);


    for i = 1:length(names)

        grad.(names{i}) = ...
            grad.(names{i})*scale;

    end

end

end


%% ============================================================
% initilize Relay Buffer
%% ============================================================

function buffer = ...
    initBuffer( ...
        capacity,...
        stateDim)

buffer.capacity = ...
    capacity;


buffer.states = ...
    zeros(stateDim,capacity);


buffer.actions = ...
    zeros(1,capacity);


buffer.rewards = ...
    zeros(1,capacity);


buffer.nextStates = ...
    zeros(stateDim,capacity);


buffer.dones = ...
    zeros(1,capacity);


buffer.pointer = 1;

buffer.count = 0;

end


%% ============================================================
% Add experience
%% ============================================================

function buffer = ...
    addBuffer( ...
        buffer,...
        state,...
        action,...
        reward,...
        nextState,...
        done)

p = buffer.pointer;


buffer.states(:,p) = ...
    state;


buffer.actions(p) = ...
    action;


buffer.rewards(p) = ...
    reward;


buffer.nextStates(:,p) = ...
    nextState;


buffer.dones(p) = ...
    double(done);


buffer.pointer = ...
    buffer.pointer + 1;


if buffer.pointer > ...
        buffer.capacity

    buffer.pointer = 1;

end


buffer.count = min( ...
    buffer.count+1,...
    buffer.capacity);

end


%% ============================================================
% Randomly sample from the experience pool
%% ============================================================

function batch = ...
    sampleBuffer( ...
        buffer,...
        batchSize)

index = ...
    randi( ...
        buffer.count,...
        1,...
        batchSize);


batch.states = ...
    buffer.states(:,index);


batch.actions = ...
    buffer.actions(index);


batch.rewards = ...
    buffer.rewards(index);


batch.nextStates = ...
    buffer.nextStates(:,index);


batch.dones = ...
    buffer.dones(index);

end


%% ============================================================
% encoding state
%% ============================================================

function x = ...
    encodeState( ...
        state,...
        nRow,...
        nCol)

[row,col] = ...
    state2rc( ...
        state,...
        nCol);


rowNorm = ...
    (row-1)/(nRow-1);


colNorm = ...
    (col-1)/(nCol-1);


x = ...
    [rowNorm;colNorm];

end


%% ============================================================
% Select the action based on the Q value
%% ============================================================

function action = argmaxRandom(Q)

maxQ = max(Q);

index = find( ...
    abs(Q-maxQ)<1e-12);

action = ...
    index( ...
        randi(length(index)));

end


%% ============================================================
% Cliff Walking State transition
%% ============================================================

function [nextState,...
          reward,...
          done,...
          hitCliff] = ...
    cliffStep( ...
        state,...
        action,...
        nRow,...
        nCol,...
        startState,...
        goalState)

[row,col] = ...
    state2rc( ...
        state,...
        nCol);


newRow = row;

newCol = col;


switch action

    case 1
        % Up
        newRow = row-1;

    case 2
        % Down
        newRow = row+1;

    case 3
        % Left
        newCol = col-1;

    case 4
        % Right
        newCol = col+1;

end


%% Reach the border

newRow = ...
    max(1,min(nRow,newRow));


newCol = ...
    max(1,min(nCol,newCol));


%% Fall off the cliff

hitCliff = ...
    newRow==nRow ...
    && newCol>=2 ...
    && newCol<=nCol-1;


if hitCliff

    reward = -100;

    nextState = ...
        startState;

    done = false;

    return;

end


%% Normal movement

nextState = ...
    rc2state( ...
        newRow,...
        newCol,...
        nCol);


reward = -1;


%% Goal

done = ...
    nextState==goalState;

end


%% ============================================================
% There are coordinates converted into status numbers
%% ============================================================

function state = ...
    rc2state( ...
        row,...
        col,...
        nCol)

state = ...
    (row-1)*nCol+col;

end


%% ============================================================
% There are status numbers converted into coordinates
%% ============================================================

function [row,col] = ...
    state2rc( ...
        state,...
        nCol)

row = ...
    floor((state-1)/nCol)+1;


col = ...
    mod(state-1,nCol)+1;

end


%% ============================================================
% 
%% ============================================================

function printPolicy( ...
    net,...
    nRow,...
    nCol,...
    startState,...
    goalState)

for r = 1:nRow

    for c = 1:nCol

        state = ...
            rc2state(r,c,nCol);


        if state == startState

            fprintf(' S ');


        elseif state == goalState

            fprintf(' G ');


        elseif ...
            r==nRow ...
            && c>=2 ...
            && c<=nCol-1

            fprintf(' C ');


        else

            x = encodeState( ...
                state,...
                nRow,...
                nCol);


            Q = forwardNet( ...
                net,...
                x);


            a = argmaxRandom(Q);


            switch a

                case 1
                    fprintf(' U ');

                case 2
                    fprintf(' D ');

                case 3
                    fprintf(' L ');

                case 4
                    fprintf(' R ');

            end

        end

    end

    fprintf('\n');

end

end


%% ============================================================
% 
%% ============================================================

function [path,...
          rewardSum,...
          cliffCount,...
          success] = ...
    testPolicy( ...
        net,...
        nRow,...
        nCol,...
        startState,...
        goalState,...
        maxSteps)

state = startState;


path = state;


rewardSum = 0;

cliffCount = 0;

success = false;


for k = 1:maxSteps

    x = encodeState( ...
        state,...
        nRow,...
        nCol);


    Q = forwardNet( ...
        net,...
        x);


    action = ...
        argmaxRandom(Q);


    [nextState,...
     reward,...
     done,...
     cliff] = ...
        cliffStep( ...
            state,...
            action,...
            nRow,...
            nCol,...
            startState,...
            goalState);


    rewardSum = ...
        rewardSum + reward;


    cliffCount = ...
        cliffCount + cliff;


    path(end+1) = ...
        nextState;


    state = nextState;


    if done

        success = true;

        break;

    end

end

end


%% ============================================================
% draw Cliff Walking path
%% ============================================================

function drawPath( ...
    path,...
    nRow,...
    nCol)

figure;

hold on;

axis equal;

xlim([0.5 nCol+0.5]);

ylim([0.5 nRow+0.5]);

set(gca,...
    'YDir','reverse',...
    'XTick',1:nCol,...
    'YTick',1:nRow);

grid on;


xlabel('Column');

ylabel('Row');

title('DQN Cliff Walking Greedy Path');


%% Cliff

for c = 2:nCol-1

    rectangle( ...
        'Position',...
        [c-0.5,...
         nRow-0.5,...
         1,...
         1],...
        'FaceColor',...
        [0.85 0.85 0.85]);

    text( ...
        c,...
        nRow,...
        'C',...
        'HorizontalAlignment',...
        'center');

end


%% Start

text( ...
    1,...
    nRow,...
    'S',...
    'FontWeight','bold',...
    'FontSize',12,...
    'HorizontalAlignment','center');


%% Goal

text( ...
    nCol,...
    nRow,...
    'G',...
    'FontWeight','bold',...
    'FontSize',12,...
    'HorizontalAlignment','center');


%% path

rows = zeros( ...
    1,...
    length(path));

cols = zeros( ...
    1,...
    length(path));


for i = 1:length(path)

    [rows(i),cols(i)] = ...
        state2rc( ...
            path(i),...
            nCol);

end


plot( ...
    cols,...
    rows,...
    'o-',...
    'LineWidth',2,...
    'MarkerSize',5);

hold off;

end