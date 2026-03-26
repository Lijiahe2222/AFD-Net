clc;         % 清除命令窗口
close all;   % 关闭所有图像窗口
clear all;   % 清除工作区

% 文件路径
dataFilePath = fullfile('E:', 'research_Code', '进行的研究', 'HSB', '07airPLS', '普通拉曼merged_column5_output.xlsx');
xFilePath = fullfile('E:', 'research_Code', '进行的研究', 'HSB', '07airPLS', '横坐标.xlsx');

% 读取数据
try
    data = readmatrix(dataFilePath, 'Sheet', 'Sheet2');   % 读取数据
    x = readmatrix(xFilePath, 'Sheet', 'Sheet2');         % 读取横坐标数据
catch ME
    disp('读取 Excel 文件时出错：');
    disp(ME.message);
    return; % 如果读取失败，终止脚本执行
end

% 绘制数据
figure(1);
plot(x, data);
title('原始数据图');
xlabel('横坐标');
ylabel('数据值');

% 使用 airPLS 进行基线校正
[Xc, Z] = airPLS(data, 500, 2, 0.1, 0.05, 30);

% 保存校正后的数据
outputFilePath = fullfile('E:', 'research_Code', '进行的研究', 'HSB', '07airPLS', '基线后普通拉曼.xlsx');
try
    writematrix(Xc, outputFilePath);  % 保存校正后的数据
catch ME
    disp('保存 Excel 文件时出错：');
    disp(ME.message);
    return;
end

% 绘制基线校正后的数据
figure(2);
plot(x, Xc);
title('基线校正后的数据');
xlabel('横坐标');
ylabel('校正后的数据值');

disp('运行成功，Over!');
