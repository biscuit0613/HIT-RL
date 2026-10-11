%% Cliff Walking - Q-learning
% 经典 4×12 Cliff Walking 环境
% Q-learning: Off-policy TD Control
%
% 状态:
%   S = 起点
%   G = 终点
%   C = Cliff
%
% 环境：
%
%   .  .  .  .  .  .  .  .  .  .  .  .
%   .  .  .  .  .  .  .  .  .  .  .  .
%   .  .  .  .  .  .  .  .  .  .  .  .
%   S  C  C  C  C  C  C  C  C  C  C  G
%
% 普通移动奖励: -1
% 掉入悬崖奖励: -100，并返回起点
%% 到达终点奖励：1000，并返回起点，或停止
%
% 动作:
%   1 = Up
%   2 = Down
%   3 = Left
%   4 = Right

clear;
clc;
close all;

%% 1. 环境参数

nRow = 4;
nCol = 12;

nState  = nRow * nCol;
nAction = 4;

% 起点
startRow = 4;
startCol = 1;
startState = sub2state(startRow, startCol, nCol);

% 终点
goalRow = 4;
goalCol = 12;
goalState = sub2state(goalRow, goalCol, nCol);

%% 2. Q-learning 参数

alpha = 0.5;       % 学习率
gamma = 1.0;       % 折扣因子

epsilonStart = 0.10;  % 初始探索率
epsilonMin   = 0.01;  % 最小探索率

numEpisodes = 5000;   % 训练回合数
maxSteps    = 1000;   % 每回合最大步数

%% 3. 初始化 Q 表

% Q(s,a)
Q = zeros(nState, nAction);

% 保存每个 Episode 的累计奖励
episodeReward = zeros(numEpisodes,1);

% 保存每个 Episode 的步数
episodeSteps = zeros(numEpisodes,1);

%% 4. Q-learning 训练

for episode = 1:numEpisodes

    %------------------------------------------
    % 4.1 epsilon
    %------------------------------------------
    % 这里使用简单线性衰减
    epsilon = max( ...
        epsilonMin, ...
        epsilonStart - ...
        (epsilonStart-epsilonMin)*(episode-1)/(numEpisodes-1));

    %------------------------------------------
    % 4.2 初始化状态
    %------------------------------------------
    state = startState;

    totalReward = 0;

    %% 一次 Episode

    for step = 1:maxSteps
        
        action=epsilonGreedy(Q,...
                            state,...
                            epsilon);
        %--------------------------------------
        % 执行动作
        %--------------------------------------
        [nextState, reward, done] = ...
            cliffStep(state, action, ...
                      nRow, nCol, ...
                      startState, goalState);

        totalReward = totalReward + reward;

        %--------------------------------------
        % 4.5  更新Q值
        %--------------------------------------
        switch done
            case 0
            maxNextQ=max(Q(nextState,:)); % SARSA: nextAction = epsilonGreedy(Q, nextState, epsilon);
            %----------------------------------
            % Q-learning TD Target. Using maximum future Q value
            %----------------------------------
            tdTarget = reward + gamma * maxNextQ;  % SARSA: tdTarget = reward + gamma * Q(nextState, nextAction);
            %----------------------------------
            % TD Error
            %----------------------------------
            tdError = tdTarget - Q(state, action);
            %----------------------------------
            % 更新 Q 值
            %----------------------------------
            Q(state, action) = Q(state, action) + alpha * tdError;
            %----------------------------------
            %  状态推进
            %----------------------------------
            % SARSA: state  = nextState;
            % SARSA:action = nextAction;
            state  = nextState;
           case -1
            tdTarget = reward;

            tdError = tdTarget - Q(state, action);

            Q(state, action) = Q(state, action) + alpha * tdError;

            break;
            case  1
            tdTarget = reward;

            tdError = tdTarget - Q(state, action);

            Q(state, action) = Q(state, action) + alpha * tdError;

            break;
        end
        
       
    end

    episodeReward(episode) = totalReward;
    episodeSteps(episode)  = step;
    
    infor = sprintf('episode = %d episodeReward= %d episodeSteps = %d ', episode, totalReward, step);
    disp(infor);
end

fprintf('Q-learning训练完成。\n');

%% 5. 得到最终贪心策略

policy = zeros(nState,1);

for s = 1:nState

    % 找最大Q值
    maxQ = max(Q(s,:));

    % 如果有多个最大值，随机选择一个
    candidates = find(Q(s,:) == maxQ);

    policy(s) = candidates(randi(length(candidates)));

end

%% 6. 显示最终策略

fprintf('\n最终策略：\n\n');

for r = 1:nRow

    for c = 1:nCol

        s = sub2state(r,c,nCol);

        % 起点
        if r == startRow && c == startCol

            fprintf(' S ');

        % 终点
        elseif r == goalRow && c == goalCol

            fprintf(' G ');

        % Cliff
        elseif r == 4 && c >= 2 && c <= 11

            fprintf(' C ');

        else

            switch policy(s)

                case 1
                    fprintf(' ↑ ');

                case 2
                    fprintf(' ↓ ');

                case 3
                    fprintf(' ← ');

                case 4
                    fprintf(' → ');

            end

        end

    end

    fprintf('\n');

end

%% 7. 根据最终贪心策略生成一条路径

state = startState;

path = state;

for k = 1:100

    % 完全利用
    action = greedyAction(Q,state);

    [nextState,~,done] = ...
        cliffStep(state,action,...
                  nRow,nCol,...
                  startState,goalState);

    path(end+1) = nextState;

    state = nextState;  %SARSA: state = nextState; action = nextAction;

    if done
        break;
    end

end

%% 8. 显示路径坐标

fprintf('\n最终贪心路径：\n');

for k = 1:length(path)

    [r,c] = state2sub(path(k),nCol);

    fprintf('(%d,%d)',r,c);

    if k < length(path)
        fprintf(' -> ');
    end

end

fprintf('\n');

%% 9. 绘制训练累计奖励

figure;

plot(episodeReward);

xlabel('Episode');
ylabel('Cumulative Reward');
title('Q-learning - Cliff Walking');
grid on;

%% 10. 绘制滑动平均累计奖励

windowSize = 30;

smoothReward = movmean(episodeReward,windowSize);

figure;

plot(smoothReward,'LineWidth',1.5);

xlabel('Episode');
ylabel('Average Cumulative Reward');
title('Q-learning Training Reward');
grid on;

%% 11. 绘制每回合步数

figure;

plot(movmean(episodeSteps,30),'LineWidth',1.5);

xlabel('Episode');
ylabel('Steps');
title('Q-learning - Steps per Episode');
grid on;


%% ============================================================
%                     局部函数
% ============================================================

%% 状态坐标 -> 状态编号
function state = sub2state(row,col,nCol)

    state = (row-1)*nCol + col;

end


%% 状态编号 -> 状态坐标
function [row,col] = state2sub(state,nCol)

    row = floor((state-1)/nCol) + 1;
    col = mod(state-1,nCol) + 1;

end


%% epsilon-greedy 动作选择
function action = epsilonGreedy(Q,state,epsilon)

    if rand < epsilon

        % Exploration
        action = randi(size(Q,2));

    else

        % Exploitation

        q = Q(state,:);

        maxQ = max(q);

        % 防止多个动作Q值相同时总选第一个
        candidates = find(q == maxQ);

        action = candidates(randi(length(candidates)));

    end

end


%% 完全贪心动作
function action = greedyAction(Q,state)

    q = Q(state,:);

    maxQ = max(q);

    candidates = find(q == maxQ);

    action = candidates(randi(length(candidates)));

end


%% Cliff Walking 环境状态转移
function [nextState,reward,done] = ...
    cliffStep(state,action,...
              nRow,nCol,...
              startState,goalState)

    % 当前坐标
    [row,col] = state2sub(state,nCol);

    %% 执行动作

    switch action

        case 1      % Up
            rowNew = row - 1;
            colNew = col;

        case 2      % Down
            rowNew = row + 1;
            colNew = col;

        case 3      % Left
            rowNew = row;
            colNew = col - 1;

        case 4      % Right
            rowNew = row;
            colNew = col + 1;

    end

    %% 边界约束

    rowNew = max(1,min(nRow,rowNew));
    colNew = max(1,min(nCol,colNew));

    %% 判断是否进入 Cliff

    isCliff = ...
        (rowNew == nRow) && ...
        (colNew >= 2) && ...
        (colNew <= nCol-1);

    if isCliff

        % 掉入悬崖

        reward = -100;

        % 返回起点
        nextState = startState;

        done = -1; %false;

        return;

    end

    nextState = sub2state(rowNew,colNew,nCol);
    %% 判断终点

    if nextState == goalState
        reward = 100;
        done = 1; %true;
        return;
    end

    %% 普通移动
    reward = -1;
    
    done = 0;

end