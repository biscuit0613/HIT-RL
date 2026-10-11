%% ============================================================
% DQN Cliff Walking
% Use the gradient descent method
%
% network
%       2 -> 64 -> 64 -> 4
%
% input states
%       [row_normalized; col_normalized]
%
% action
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

rng(1);	% Random number seed


%% ============================================================
% 1. Environment�境
%% ============================================================

nRow = 4;
nCol = 12;

nAction = 4;	% numbers of action

startState = rc2state(4,1,nCol); % Convert the coordinates to state numbers, start state

goalState = rc2state(4,12,nCol); % Convert the coordinates to state numbers, goal state


%% ============================================================
% 2. DQN parameters
%% ============================================================

numEpisodes = 5000;

maxSteps = 500;

gamma = 0.99;


%% ============================================================
% Gradient descent learning rate
%% ============================================================

learningRate = 5e-4;


%% epsilon-greedy

epsilonStart = 1.0;

epsilonMin = 0.05;

epsilonDecay = 0.995;


%% Replay Buffer

bufferCapacity = 10000;

batchSize = 64;

warmupSize = 500;


%% Target Network

targetUpdateFreq = 200;


%% gradient limitation

gradientClip = 10;


%% ============================================================
% 3. Network structure 
%% ============================================================

inputDim = 2;

hidden1 = 32;

hidden2 = 32;

outputDim = 4;


%% ============================================================
% 4. 初始化Online Network
%% ============================================================

onlineNet = initNetwork( ...
    inputDim,...
    hidden1,...
    hidden2,...
    outputDim);


%% ============================================================
% 5. 初始化Target Network
%% ============================================================

targetNet = onlineNet;


%% ============================================================
% 6. Replay Buffer
%% ============================================================

buffer = initBuffer( ...
    bufferCapacity,...
    inputDim);


%% ============================================================
% 7. 训练记录
%% ============================================================

episodeReward = ...
    zeros(numEpisodes,1);

episodeSteps = ...
    zeros(numEpisodes,1);

episodeCliff = ...
    zeros(numEpisodes,1);

episodeLoss = ...
    nan(numEpisodes,1);


learnStep = 0;


%% ============================================================
% 8. DQN训练
%% ============================================================

for episode = 1:numEpisodes

    %% epsilon衰减

    epsilon = max( ...
        epsilonMin,...
        epsilonStart * ...
        epsilonDecay^(episode-1));


    %% 初始状�??

    state = startState;


    totalReward = 0;

    cliffCount = 0;

    lossSum = 0;

    lossCount = 0;


    %% ========================================================
    % �?个Episode
    %% ========================================================

    for step = 1:maxSteps


        %% ----------------------------------------------------
        % 8.1 状�?�编�?
        %% ----------------------------------------------------

        stateVector = ...
            encodeState( ...
                state,...
                nRow,...
                nCol);


        %% ----------------------------------------------------
        % 8.2 Online Network前向传播
        %% ----------------------------------------------------

        Q = forwardNet( ...
            onlineNet,...
            stateVector);


        %% ----------------------------------------------------
        % 8.3 epsilon-greedy
        %% ----------------------------------------------------

        if rand < epsilon

            %% Exploration

            action = ...
                randi(nAction);

        else

            %% Exploitation

            action = ...
                randomArgMax(Q);

        end


        %% ----------------------------------------------------
        % 8.4 与环境交�?
        %% ----------------------------------------------------

        [nextState,...
         reward,...
         done,...
         hitCliff] = ...
            cliffStep( ...
                state,...
                action,...
                nRow,...
                nCol,...
                startState,...
                goalState);


        %% 下一状�?�编�?

        nextStateVector = ...
            encodeState( ...
                nextState,...
                nRow,...
                nCol);


        %% 统计奖励

        totalReward = ...
            totalReward + reward;


        cliffCount = ...
            cliffCount + hitCliff;


        %% ----------------------------------------------------
        % 8.5 保存经验
        %
        % e = (s,a,r,s',done)
        %% ----------------------------------------------------

        buffer = addBuffer( ...
            buffer,...
            stateVector,...
            action,...
            reward,...
            nextStateVector,...
            done);


        %% ----------------------------------------------------
        % 8.6 Replay Buffer数量足够后训�?
        %% ----------------------------------------------------

        if buffer.count >= ...
                max(warmupSize,batchSize)


            %% ================================================
            % 随机抽取mini-batch
            %% ================================================

            batch = ...
                sampleBuffer( ...
                    buffer,...
                    batchSize);


            %% ================================================
            % Online Network
            %
            % Q(s_i,a;theta)
            %% ================================================

            [Qall,cache] = ...
                forwardNet( ...
                    onlineNet,...
                    batch.states);


            %% 每个样本实际执行动作对应的Q�?

            index = ...
                sub2ind( ...
                    size(Qall),...
                    batch.actions,...
                    1:batchSize);


            Qpredict = ...
                Qall(index);


            %% ================================================
            % Target Network
            %
            % Q_target(s'_i,a;theta-)
            %% ================================================

            Qnext = ...
                forwardNet( ...
                    targetNet,...
                    batch.nextStates);


            %% 下一状�?�最大Q�?

            maxNextQ = ...
                max(Qnext,[],1);


            %% ================================================
            % 计算TD Target
            %
            % y_i =
            %
            % r_i +
            % gamma(1-d_i)
            % max Q_target(s'_i,a')
            %% ================================================

            target = ...
                batch.rewards ...
                + gamma .* ...
                (1-batch.dones) .* ...
                maxNextQ;


            %% ================================================
            % TD Error
            %% ================================================

            tdError = ...
                Qpredict - target;


            %% ================================================
            % MSE损失函数
            %
            % L =
            % 1/B sum (Q-y)^2
            %% ================================================

            loss = ...
                mean(tdError.^2);


            lossSum = ...
                lossSum + loss;


            lossCount = ...
                lossCount + 1;


            %% ================================================
            % 输出层梯�?
            %
            % dL/dQ =
            % 2(Q-y)/B
            %% ================================================

            dQ = ...
                zeros(size(Qall));


            dQ(index) = ...
                (2/batchSize) ...
                .* tdError;


            %% ================================================
            % 反向传播
            %% ================================================

            gradient = ...
                backwardNet( ...
                    onlineNet,...
                    cache,...
                    dQ);


            %% ================================================
            % 梯度裁剪
            %% ================================================

            gradient = ...
                clipGradient( ...
                    gradient,...
                    gradientClip);


            %% ================================================
            % 普�?�梯度下�?
            %
            % theta <-
            %
            % theta - eta*gradient
            %% ================================================

            onlineNet = ...
                gradientDescentUpdate( ...
                    onlineNet,...
                    gradient,...
                    learningRate);


            learnStep = ...
                learnStep + 1;


            %% ================================================
            % Target Network更新
            %
            % theta- <- theta
            %% ================================================

            if mod( ...
                    learnStep,...
                    targetUpdateFreq) == 0

                targetNet = ...
                    onlineNet;

            end

        end


        %% ----------------------------------------------------
        % 8.7 状�?�推�?
        %% ----------------------------------------------------

        state = nextState;


        %% 到达目标

        if done

            break;

        end

    end


    %% ========================================================
    % 保存训练结果
    %% ========================================================

    episodeReward(episode) = ...
        totalReward;


    episodeSteps(episode) = ...
        step;


    episodeCliff(episode) = ...
        cliffCount;


    if lossCount > 0

        episodeLoss(episode) = ...
            lossSum/lossCount;

    end


    %% ========================================================
    % 显示训练过程
    %% ========================================================

    if mod(episode,100) == 0

        k0 = ...
            max(1,episode-99);


        fprintf( ...
            ['Episode=%4d  ' ...
             'epsilon=%.3f  ' ...
             'MeanReward=%8.2f  ' ...
             'MeanSteps=%7.2f  ' ...
             'MeanCliff=%5.2f\n'],...
             episode,...
             epsilon,...
             mean(episodeReward(k0:episode)),...
             mean(episodeSteps(k0:episode)),...
             mean(episodeCliff(k0:episode)));

    end

end


fprintf('\nDQN Training Finished.\n');


%% ============================================================
% 9. 输出�?终策�?
%% ============================================================

fprintf('\nGreedy Policy:\n\n');


printPolicy( ...
    onlineNet,...
    nRow,...
    nCol,...
    startState,...
    goalState);


%% ============================================================
% 10. 测试�?终策�?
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


fprintf('\nTest Result:\n');


fprintf( ...
    'Reward = %.1f\n',...
    testReward);


fprintf( ...
    'Cliff Falls = %d\n',...
    testCliff);


if success

    fprintf('Reached Goal.\n');

else

    fprintf('Did NOT Reach Goal.\n');

end


%% ============================================================
% 11. 打印路径
%% ============================================================

fprintf('\nPath:\n');


for i = 1:length(path)

    [r,c] = ...
        state2rc( ...
            path(i),...
            nCol);


    fprintf( ...
        '(%d,%d)',...
        r,c);


    if i < length(path)

        fprintf(' -> ');

    end

end


fprintf('\n');


%% ============================================================
% 12. Reward曲线
%% ============================================================

window = 50;


figure;


plot( ...
    episodeReward,...
    'LineWidth',0.5);


hold on;


plot( ...
    movmean(episodeReward,window),...
    'LineWidth',2);


xlabel('Episode');

ylabel('Return');

title('DQN Cliff Walking - Gradient Descent');

legend( ...
    'Episode Return',...
    'Moving Average');

grid on;


%% ============================================================
% 13. Steps
%% ============================================================

figure;


plot( ...
    movmean(episodeSteps,window),...
    'LineWidth',2);


xlabel('Episode');

ylabel('Steps');

title('Steps per Episode');

grid on;


%% ============================================================
% 14. Cliff次数
%% ============================================================

figure;


plot( ...
    movmean(episodeCliff,window),...
    'LineWidth',2);


xlabel('Episode');

ylabel('Cliff Falls');

title('Cliff Falls');

grid on;


%% ============================================================
% 15. Loss曲线
%% ============================================================

valid = ...
    ~isnan(episodeLoss);


figure;


plot( ...
    find(valid),...
    episodeLoss(valid));


xlabel('Episode');

ylabel('MSE Loss');

title('DQN Training Loss');

grid on;


%% ============================================================
% 16. �?终路�?
%% ============================================================

drawPath( ...
    path,...
    nRow,...
    nCol);



%% ============================================================
%
%               以下为局部函�?
%
%% ============================================================


%% ============================================================
% 初始化神经网�?
%% ============================================================

function net = ...
    initNetwork( ...
        inputDim,...
        hidden1,...
        hidden2,...
        outputDim)


%% He初始�?

net.W1 = ...
    randn(hidden1,inputDim) ...
    * sqrt(2/inputDim);


net.b1 = ...
    zeros(hidden1,1);


net.W2 = ...
    randn(hidden2,hidden1) ...
    * sqrt(2/hidden1);


net.b2 = ...
    zeros(hidden2,1);


net.W3 = ...
    randn(outputDim,hidden2) ...
    * sqrt(2/hidden2);


net.b3 = ...
    zeros(outputDim,1);

end



%% ============================================================
% 前向传播
%% ============================================================

function [Q,cache] = ...
    forwardNet(net,X)


%% ------------------------------------------------------------
% 第一�?
%% ------------------------------------------------------------

Z1 = ...
    bsxfun( ...
        @plus,...
        net.W1*X,...
        net.b1);


%% ReLU

H1 = ...
    max(0,Z1);


%% ------------------------------------------------------------
% 第二�?
%% ------------------------------------------------------------

Z2 = ...
    bsxfun( ...
        @plus,...
        net.W2*H1,...
        net.b2);


%% ReLU

H2 = ...
    max(0,Z2);


%% ------------------------------------------------------------
% 输出�?
%% ------------------------------------------------------------

Q = ...
    bsxfun( ...
        @plus,...
        net.W3*H2,...
        net.b3);


%% 保存中间变量

if nargout > 1

    cache.X = X;

    cache.Z1 = Z1;

    cache.H1 = H1;

    cache.Z2 = Z2;

    cache.H2 = H2;

end

end



%% ============================================================
% 反向传播
%% ============================================================

function grad = ...
    backwardNet( ...
        net,...
        cache,...
        dQ)


%% ============================================================
% 输出�?
%% ============================================================

grad.W3 = ...
    dQ * cache.H2';


grad.b3 = ...
    sum(dQ,2);


%% ============================================================
% 第二隐藏�?
%% ============================================================

dH2 = ...
    net.W3' * dQ;


%% ReLU梯度

dZ2 = ...
    dH2 ...
    .* (cache.Z2 > 0);


grad.W2 = ...
    dZ2 * cache.H1';


grad.b2 = ...
    sum(dZ2,2);


%% ============================================================
% 第一隐藏�?
%% ============================================================

dH1 = ...
    net.W2' * dZ2;


dZ1 = ...
    dH1 ...
    .* (cache.Z1 > 0);


grad.W1 = ...
    dZ1 * cache.X';


grad.b1 = ...
    sum(dZ1,2);

end



%% ============================================================
% �?基本的梯度下�?
%% ============================================================

function net = ...
    gradientDescentUpdate( ...
        net,...
        grad,...
        learningRate)


%% W1

net.W1 = ...
    net.W1 ...
    - learningRate ...
    * grad.W1;


%% b1

net.b1 = ...
    net.b1 ...
    - learningRate ...
    * grad.b1;


%% W2

net.W2 = ...
    net.W2 ...
    - learningRate ...
    * grad.W2;


%% b2

net.b2 = ...
    net.b2 ...
    - learningRate ...
    * grad.b2;


%% W3

net.W3 = ...
    net.W3 ...
    - learningRate ...
    * grad.W3;


%% b3

net.b3 = ...
    net.b3 ...
    - learningRate ...
    * grad.b3;

end



%% ============================================================
% 梯度裁剪
%% ============================================================

function grad = ...
    clipGradient( ...
        grad,...
        maxNorm)


names = ...
    fieldnames(grad);


sumSquare = 0;


for i = 1:length(names)

    g = ...
        grad.(names{i});


    sumSquare = ...
        sumSquare ...
        + sum(g(:).^2);

end


totalNorm = ...
    sqrt(sumSquare);


if totalNorm > maxNorm

    scale = ...
        maxNorm ...
        /(totalNorm+1e-12);


    for i = 1:length(names)

        name = names{i};


        grad.(name) = ...
            grad.(name) ...
            * scale;

    end

end

end



%% ============================================================
% 初始化Replay Buffer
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
% 添加经验
%% ============================================================

function buffer = ...
    addBuffer( ...
        buffer,...
        state,...
        action,...
        reward,...
        nextState,...
        done)


index = ...
    buffer.pointer;


buffer.states(:,index) = ...
    state;


buffer.actions(index) = ...
    action;


buffer.rewards(index) = ...
    reward;


buffer.nextStates(:,index) = ...
    nextState;


buffer.dones(index) = ...
    double(done);


%% 更新指针

buffer.pointer = ...
    buffer.pointer + 1;


if buffer.pointer > ...
        buffer.capacity

    buffer.pointer = 1;

end


buffer.count = ...
    min( ...
        buffer.count+1,...
        buffer.capacity);

end



%% ============================================================
% Replay Buffer随机采样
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
% 状�?�编�?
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


rowNormalized = ...
    (row-1)/(nRow-1);


colNormalized = ...
    (col-1)/(nCol-1);


x = ...
    [rowNormalized;
     colNormalized];

end



%% ============================================================
% Argmax
%% ============================================================

function action = ...
    randomArgMax(Q)


maxQ = ...
    max(Q);


index = ...
    find( ...
        abs(Q-maxQ) ...
        < 1e-12);


action = ...
    index( ...
        randi(length(index)));

end



%% ============================================================
% Cliff Walking环境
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


%% 动作

switch action

    case 1

        %% Up
        newRow = row-1;


    case 2

        %% Down
        newRow = row+1;


    case 3

        %% Left
        newCol = col-1;


    case 4

        %% Right
        newCol = col+1;

end


%% 边界

newRow = ...
    max(1,min(nRow,newRow));


newCol = ...
    max(1,min(nCol,newCol));


%% Cliff

hitCliff = ...
    newRow == nRow ...
    && newCol >= 2 ...
    && newCol <= nCol-1;


if hitCliff

    reward = -100;

    nextState = startState;

    done = false;

    return;

end


%% 普�?�移�?

nextState = ...
    rc2state( ...
        newRow,...
        newCol,...
        nCol);


reward = -1;


%% Goal

done = ...
    nextState == goalState;

end



%% ============================================================
% 坐标 -> 状�??
%% ============================================================

function state = ...
    rc2state( ...
        row,...
        col,...
        nCol)


state = ...
    (row-1)*nCol ...
    + col;

end



%% ============================================================
% 状�?? -> 坐标
%% ============================================================

function [row,col] = ...
    state2rc( ...
        state,...
        nCol)


row = ...
    floor( ...
        (state-1)/nCol) ...
    + 1;


col = ...
    mod( ...
        state-1,...
        nCol) ...
    + 1;

end



%% ============================================================
% 打印策略
%% ============================================================

function printPolicy( ...
    net,...
    nRow,...
    nCol,...
    startState,...
    goalState)


for row = 1:nRow


    for col = 1:nCol


        state = ...
            rc2state( ...
                row,...
                col,...
                nCol);


        if state == startState


            fprintf(' S ');


        elseif state == goalState


            fprintf(' G ');


        elseif ...
            row == nRow ...
            && col >= 2 ...
            && col <= nCol-1


            fprintf(' C ');


        else


            x = ...
                encodeState( ...
                    state,...
                    nRow,...
                    nCol);


            Q = ...
                forwardNet( ...
                    net,...
                    x);


            action = ...
                randomArgMax(Q);


            switch action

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
% �?终策略测�?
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


state = ...
    startState;


path = ...
    state;


rewardSum = 0;


cliffCount = 0;


success = false;


for k = 1:maxSteps


    x = ...
        encodeState( ...
            state,...
            nRow,...
            nCol);


    Q = ...
        forwardNet( ...
            net,...
            x);


    action = ...
        randomArgMax(Q);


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


    state = ...
        nextState;


    if done

        success = true;

        break;

    end

end

end



%% ============================================================
% 绘制�?终路�?
%% ============================================================

function drawPath( ...
    path,...
    nRow,...
    nCol)


figure;

hold on;

axis equal;


xlim( ...
    [0.5,nCol+0.5]);


ylim( ...
    [0.5,nRow+0.5]);


set( ...
    gca,...
    'YDir','reverse',...
    'XTick',1:nCol,...
    'YTick',1:nRow);


grid on;


xlabel('Column');

ylabel('Row');


title( ...
    'DQN Cliff Walking - Greedy Path');


%% Cliff区域

for c = 2:nCol-1


    rectangle( ...
        'Position',...
        [c-0.5,...
         nRow-0.5,...
         1,...
         1],...
        'FaceColor',...
        [0.85,0.85,0.85]);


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
    'HorizontalAlignment',...
    'center');


%% Goal

text( ...
    nCol,...
    nRow,...
    'G',...
    'FontWeight','bold',...
    'FontSize',12,...
    'HorizontalAlignment',...
    'center');


%% 路径

rows = ...
    zeros(1,length(path));


cols = ...
    zeros(1,length(path));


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