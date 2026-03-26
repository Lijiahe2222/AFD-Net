clc;         %清除命令窗口行
close all;   %清除图像窗口
clear all；   %清除工作区

data = xlsread('【原始数据】505-2500波数_结膜炎13+健康46.xlsx','Sheet1');   %读取特征值数据
data = data(:,2:end);  
x = xlsread('【原始数据】505-2500波数_结膜炎13+健康46.xlsx','坐标');   %读取横坐标数据
figure(1)
plot(x,data);

[sg]=sg_smooth(data,9)   %多项式阶次order=9
%[sg]=sg_smooth(data,order)
xlswrite('【预处理后】505-2500波数_结膜炎13+健康46.xlsx',sg);
figure(2)
plot(x,sg);

disp('运行成功，Over!');