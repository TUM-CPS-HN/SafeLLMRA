import rclpy, sys, math, time, numpy as np
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
SEED=int(sys.argv[1]); NSTEPS=int(sys.argv[2]); OUT=sys.argv[3]
rng=np.random.default_rng(SEED)
class Ex(Node):
    def __init__(self):
        super().__init__('excite', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.pub=self.create_publisher(Twist,'/cmd_vel',10)
        self.create_subscription(Odometry,'/odom',self.cb,50)
        self.odom=None; self.rows=[]; self.hold=0; self.u=(0.0,0.0); self.next_t=None; self.done=False
    def cb(self,m):
        t=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
        p=m.pose.pose; q=p.orientation
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        self.odom=(t,p.position.x,p.position.y,yaw,m.twist.twist.linear.x,m.twist.twist.angular.z)
        if self.next_t is None: self.next_t=math.ceil(t*10)/10+0.5
        if t>=self.next_t-1e-6 and not self.done:
            if self.hold<=0:
                self.u=(float(rng.uniform(0,0.5)), float(rng.uniform(-0.5,0.5)))
                if rng.random()<0.12: self.u=(0.0, float(rng.uniform(-0.5,0.5)))   # include stops
                self.hold=int(rng.integers(3,6))
            self.hold-=1
            self.rows.append(self.odom+self.u)
            tw=Twist(); tw.linear.x=self.u[0]; tw.angular.z=self.u[1]; self.pub.publish(tw)
            self.next_t+=0.1
            if len(self.rows)>=NSTEPS+1: self.done=True
rclpy.init(); n=Ex(); t0=time.time()
while rclpy.ok() and not n.done and time.time()-t0<float(sys.argv[4]):
    rclpy.spin_once(n,timeout_sec=0.05)
n.pub.publish(Twist())
a=np.array(n.rows); np.save(OUT,a)
print('rows',a.shape,'wall',round(time.time()-t0,1),'sim',round(a[-1,0]-a[0,0],1) if len(a)>1 else 0)
