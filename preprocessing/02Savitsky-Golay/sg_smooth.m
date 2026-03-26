function [sg]=sg_smooth(x,oder)  %多项式阶次order
[m,n]=size(x);
sg=zeros(m,n);
for i=1:m
sg(i,:)=SMOOTH(x(i,:),oder,'sgolay',2);
 end