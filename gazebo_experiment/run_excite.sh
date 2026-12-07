source /home/claude/rosenv.sh
cd /home/claude/gzexp
gzserver $CONDA_PREFIX/share/turtlebot3_gazebo/worlds/empty_world.world -s libgazebo_ros_init.so -s libgazebo_ros_factory.so > gz_ex.log 2>&1 &
sleep 12
ros2 run gazebo_ros spawn_entity.py -entity burger -file /home/claude/gzexp/burger_fast.sdf -x 0 -y 0 -z 0.01 > spawn_ex.log 2>&1
sleep 3
python excite.py $1 $2 $3 $4
pkill -9 gzserver
