
# Dependencies installation
sudo apt update
sudo apt install libeigen3-dev

chmod +x cplex_studio*.bin

sudo wget https://github.com/Kitware/CMake/releases/download/v3.22.1/cmake-3.22.1-linux-x86_64.sh
sudo chmod +x cmake-3.22.1-linux-x86_64.sh
sudo ./cmake-3.22.1-linux-x86_64.sh --skip-license --prefix=/usr/bin

# system-1
for INST in LKCChard CLKhard hardCLK-easyLKCC; do
  ./TSP --train-instance $INST > logs/log_$INST.txt 2>&1
done
# system 2
for INST in LKCCeasy CLKeasy random; do
  ./TSP --train-instance $INST > logs/log_$INST.txt 2>&1
done

# system 3
./TSP --train-instance easyCLK-hardLKCC > logs/log_easyCLK.txt 2>&1

# test
./TSP --train-instance LKCChard > logs/log_new_methodLKCChard.txt 2>&1