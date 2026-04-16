#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
flywire_exam.py - Flybody 项目综合测试与仿真程序

本程序集成了 flybody 项目的各模块功能，实现：
1. 果蝇模型测试
2. 任务环境测试
3. 仿真演示与可视化
4. 性能基准测试
5. 动作/观测空间分析
6. 奖励系统验证
7. 终止条件检测

作者: Flybody Exam Generator
日期: 2024
"""

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# 抑制警告
warnings.filterwarnings('ignore')

# ============================================
# 模块导入检测与兼容性处理
# ============================================

def check_dependencies() -> Dict[str, bool]:
    """检查所有依赖库是否可用"""
    deps = {
        'numpy': False,
        'dm_control': False,
        'mujoco': False,
        'flybody': False,
        'matplotlib': False,
        'h5py': False,
        'mediapy': False,
    }
    
    try:
        import numpy
        deps['numpy'] = True
    except ImportError:
        pass
    
    try:
        import dm_control
        deps['dm_control'] = True
    except ImportError:
        pass
    
    try:
        import mujoco
        deps['mujoco'] = True
    except ImportError:
        pass
    
    try:
        import flybody
        deps['flybody'] = True
    except ImportError:
        pass
    
    try:
        import matplotlib
        deps['matplotlib'] = True
    except ImportError:
        pass
    
    try:
        import h5py
        deps['h5py'] = True
    except ImportError:
        pass
    
    try:
        import mediapy
        deps['mediapy'] = True
    except ImportError:
        pass
    
    return deps


# ============================================
# 数据类定义
# ============================================

@dataclass
class TestResult:
    """测试结果数据类"""
    test_name: str
    passed: bool
    duration: float
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvironmentInfo:
    """环境信息数据类"""
    name: str
    observation_spec: Dict[str, Any]
    action_spec: Dict[str, Any]
    reward_spec: Dict[str, Any]
    discount_spec: Dict[str, Any]
    physics_timestep: float
    control_timestep: float
    time_limit: float


@dataclass
class SimulationStats:
    """仿真统计数据类"""
    total_steps: int
    total_time: float
    avg_step_time: float
    total_reward: float
    avg_reward: float
    episode_length: float
    termination_reason: str


# ============================================
# 核心测试类
# ============================================

class FlybodyExam:
    """Flybody 综合测试与仿真类"""
    
    def __init__(self, verbose: bool = True, output_dir: str = "./flybody_results"):
        """
        初始化测试环境
        
        Args:
            verbose: 是否输出详细日志
            output_dir: 结果输出目录
        """
        self.verbose = verbose
        self.output_dir = output_dir
        self.results: List[TestResult] = []
        self.env_cache: Dict[str, Any] = {}
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 检查依赖
        self.dependencies = check_dependencies()
        self._log(f"依赖检查完成: {self.dependencies}")
        
        # 初始化模块引用
        self._init_modules()
    
    def _log(self, message: str, level: str = "INFO"):
        """日志输出"""
        if self.verbose:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] [{level}] {message}")
    
    def _init_modules(self):
        """初始化模块引用"""
        self.flybody_available = self.dependencies.get('flybody', False)
        self.dm_control_available = self.dependencies.get('dm_control', False)
        
        if self.flybody_available:
            try:
                import flybody
                from flybody.fruitfly import fruitfly
                from flybody import fly_envs
                from flybody.tasks import constants
                from flybody import utils as flybody_utils
                
                self.flybody = flybody
                self.fruitfly_module = fruitfly
                self.fly_envs = fly_envs
                self.task_constants = constants
                self.flybody_utils = flybody_utils
                
                self._log("Flybody 模块加载成功")
            except Exception as e:
                self._log(f"Flybody 模块加载失败: {e}", "WARNING")
                self.flybody_available = False
        
        if self.dm_control_available:
            try:
                from dm_control import composer
                from dm_control import mjcf
                from dm_control.locomotion.arenas import floors
                
                self.composer = composer
                self.mjcf = mjcf
                self.floors = floors
                
                self._log("dm_control 模块加载成功")
            except Exception as e:
                self._log(f"dm_control 模块加载失败: {e}", "WARNING")
                self.dm_control_available = False
    
    # ============================================
    # 测试模块 1: 依赖与环境检测
    # ============================================
    
    def test_dependencies(self) -> TestResult:
        """测试依赖库完整性"""
        start_time = time.time()
        self._log("=" * 60)
        self._log("测试模块 1: 依赖与环境检测")
        self._log("=" * 60)
        
        missing = [k for k, v in self.dependencies.items() if not v]
        passed = len(missing) == 0
        
        details = {
            "all_dependencies": self.dependencies,
            "missing_dependencies": missing,
            "python_version": sys.version,
            "numpy_version": np.__version__ if self.dependencies['numpy'] else "N/A"
        }
        
        if passed:
            message = "所有依赖库已正确安装"
        else:
            message = f"缺少依赖库: {', '.join(missing)}"
        
        result = TestResult(
            test_name="dependencies_check",
            passed=passed,
            duration=time.time() - start_time,
            message=message,
            details=details
        )
        self.results.append(result)
        self._log(f"结果: {'通过' if passed else '失败'} - {message}")
        return result
    
    # ============================================
    # 测试模块 2: 果蝇模型测试
    # ============================================
    
    def test_fruitfly_model(self) -> TestResult:
        """测试果蝇模型创建与基本功能"""
        start_time = time.time()
        self._log("=" * 60)
        self._log("测试模块 2: 果蝇模型测试")
        self._log("=" * 60)
        
        if not self.flybody_available:
            result = TestResult(
                test_name="fruitfly_model",
                passed=False,
                duration=time.time() - start_time,
                message="Flybody 模块不可用",
                details={}
            )
            self.results.append(result)
            return result
        
        try:
            # 创建果蝇模型
            walker = self.fruitfly_module.FruitFly(
                name='test_fly',
                use_legs=True,
                use_wings=True,
                use_mouth=False,
                use_antennae=False,
            )
            
            # 获取模型信息
            mjcf_model = walker.mjcf_model
            
            # 统计模型组件
            bodies = mjcf_model.find_all('body')
            joints = mjcf_model.find_all('joint')
            actuators = mjcf_model.find_all('actuator')
            sensors = mjcf_model.find_all('sensor')
            geoms = mjcf_model.find_all('geom')
            
            details = {
                "num_bodies": len(bodies),
                "num_joints": len(joints),
                "num_actuators": len(actuators),
                "num_sensors": len(sensors),
                "num_geoms": len(geoms),
                "body_names": [b.name for b in bodies[:20]],  # 前20个
                "joint_names": [j.name for j in joints[:20]],
                "actuator_names": [a.name for a in actuators[:20]],
            }
            
            self._log(f"模型统计:")
            self._log(f"  - 身体部件数量: {details['num_bodies']}")
            self._log(f"  - 关节数量: {details['num_joints']}")
            self._log(f"  - 执行器数量: {details['num_actuators']}")
            self._log(f"  - 传感器数量: {details['num_sensors']}")
            self._log(f"  - 几何体数量: {details['num_geoms']}")
            
            result = TestResult(
                test_name="fruitfly_model",
                passed=True,
                duration=time.time() - start_time,
                message="果蝇模型创建成功",
                details=details
            )
            
        except Exception as e:
            result = TestResult(
                test_name="fruitfly_model",
                passed=False,
                duration=time.time() - start_time,
                message=f"果蝇模型测试失败: {str(e)}",
                details={"error": str(e)}
            )
        
        self.results.append(result)
        self._log(f"结果: {'通过' if result.passed else '失败'} - {result.message}")
        return result
    
    # ============================================
    # 测试模块 3: 任务环境测试
    # ============================================
    
    def test_task_environments(self) -> List[TestResult]:
        """测试各种任务环境"""
        self._log("=" * 60)
        self._log("测试模块 3: 任务环境测试")
        self._log("=" * 60)
        
        results = []
        
        if not self.flybody_available:
            result = TestResult(
                test_name="task_environments",
                passed=False,
                duration=0,
                message="Flybody 模块不可用",
                details={}
            )
            results.append(result)
            self.results.extend(results)
            return results
        
        # 测试的环境列表
        env_creators = {
            "template_task": lambda: self.fly_envs.template_task(),
            "walk_on_ball": lambda: self.fly_envs.walk_on_ball(),
            "walk_imitation": lambda: self.fly_envs.walk_imitation(),
            "flight_imitation": lambda: self.fly_envs.flight_imitation(),
            "vision_guided_flight_bumps": lambda: self.fly_envs.vision_guided_flight(bumps_or_trench='bumps'),
            "vision_guided_flight_trench": lambda: self.fly_envs.vision_guided_flight(bumps_or_trench='trench'),
        }
        
        for env_name, env_creator in env_creators.items():
            start_time = time.time()
            self._log(f"\n测试环境: {env_name}")
            
            try:
                env = env_creator()
                
                # 获取环境规格
                obs_spec = env.observation_spec()
                action_spec = env.action_spec()
                reward_spec = env.reward_spec()
                discount_spec = env.discount_spec()
                
                # 解析规格
                obs_info = {}
                for key, spec in obs_spec.items():
                    obs_info[key] = {
                        "shape": list(spec.shape) if hasattr(spec, 'shape') else None,
                        "dtype": str(spec.dtype) if hasattr(spec, 'dtype') else None,
                    }
                
                action_info = {
                    "shape": list(action_spec.shape) if hasattr(action_spec, 'shape') else None,
                    "minimum": action_spec.minimum.tolist() if hasattr(action_spec, 'minimum') else None,
                    "maximum": action_spec.maximum.tolist() if hasattr(action_spec, 'maximum') else None,
                }
                
                # 重置环境测试
                timestep = env.reset()
                
                details = {
                    "observation_spec": obs_info,
                    "action_spec": action_info,
                    "num_observations": len(obs_spec),
                    "action_dim": action_spec.shape[0] if hasattr(action_spec, 'shape') else 0,
                    "reset_success": timestep is not None,
                }
                
                self._log(f"  观测数量: {details['num_observations']}")
                self._log(f"  动作维度: {details['action_dim']}")
                
                # 缓存环境
                self.env_cache[env_name] = env
                
                result = TestResult(
                    test_name=f"env_{env_name}",
                    passed=True,
                    duration=time.time() - start_time,
                    message=f"环境 {env_name} 创建成功",
                    details=details
                )
                
            except Exception as e:
                self._log(f"  错误: {str(e)}", "ERROR")
                result = TestResult(
                    test_name=f"env_{env_name}",
                    passed=False,
                    duration=time.time() - start_time,
                    message=f"环境 {env_name} 测试失败: {str(e)}",
                    details={"error": str(e)}
                )
            
            results.append(result)
            self._log(f"  结果: {'通过' if result.passed else '失败'}")
        
        self.results.extend(results)
        return results
    
    # ============================================
    # 测试模块 4: 动作空间测试
    # ============================================
    
    def test_action_space(self, env_name: str = "template_task") -> TestResult:
        """测试动作空间"""
        start_time = time.time()
        self._log("=" * 60)
        self._log("测试模块 4: 动作空间测试")
        self._log("=" * 60)
        
        if env_name not in self.env_cache:
            # 尝试创建环境
            if self.flybody_available:
                try:
                    self.env_cache[env_name] = self.fly_envs.template_task()
                except Exception as e:
                    result = TestResult(
                        test_name="action_space",
                        passed=False,
                        duration=time.time() - start_time,
                        message=f"无法创建环境: {str(e)}",
                        details={}
                    )
                    self.results.append(result)
                    return result
            else:
                result = TestResult(
                    test_name="action_space",
                    passed=False,
                    duration=time.time() - start_time,
                    message="Flybody 模块不可用",
                    details={}
                )
                self.results.append(result)
                return result
        
        env = self.env_cache[env_name]
        action_spec = env.action_spec()
        
        try:
            # 测试各种动作
            test_actions = {
                "zero_action": np.zeros(action_spec.shape),
                "random_action": np.random.uniform(
                    action_spec.minimum, 
                    action_spec.maximum
                ),
                "min_action": action_spec.minimum.copy(),
                "max_action": action_spec.maximum.copy(),
                "mid_action": (action_spec.minimum + action_spec.maximum) / 2,
            }
            
            results_detail = {}
            
            for action_name, action in test_actions.items():
                try:
                    timestep = env.reset()
                    new_timestep = env.step(action)
                    results_detail[action_name] = {
                        "success": True,
                        "reward": float(new_timestep.reward) if new_timestep.reward else 0.0,
                        "step_type": int(new_timestep.step_type),
                    }
                    self._log(f"  {action_name}: 成功, 奖励={results_detail[action_name]['reward']:.4f}")
                except Exception as e:
                    results_detail[action_name] = {
                        "success": False,
                        "error": str(e)
                    }
                    self._log(f"  {action_name}: 失败 - {str(e)}", "ERROR")
            
            passed = all(r.get("success", False) for r in results_detail.values())
            
            details = {
                "action_dim": action_spec.shape[0],
                "action_range": {
                    "min": action_spec.minimum.tolist(),
                    "max": action_spec.maximum.tolist(),
                },
                "test_results": results_detail,
            }
            
            result = TestResult(
                test_name="action_space",
                passed=passed,
                duration=time.time() - start_time,
                message="动作空间测试完成" if passed else "部分动作测试失败",
                details=details
            )
            
        except Exception as e:
            result = TestResult(
                test_name="action_space",
                passed=False,
                duration=time.time() - start_time,
                message=f"动作空间测试失败: {str(e)}",
                details={"error": str(e)}
            )
        
        self.results.append(result)
        self._log(f"结果: {'通过' if result.passed else '失败'} - {result.message}")
        return result
    
    # ============================================
    # 测试模块 5: 观测空间测试
    # ============================================
    
    def test_observation_space(self, env_name: str = "template_task") -> TestResult:
        """测试观测空间"""
        start_time = time.time()
        self._log("=" * 60)
        self._log("测试模块 5: 观测空间测试")
        self._log("=" * 60)
        
        if env_name not in self.env_cache:
            if self.flybody_available:
                try:
                    self.env_cache[env_name] = self.fly_envs.template_task()
                except Exception as e:
                    result = TestResult(
                        test_name="observation_space",
                        passed=False,
                        duration=time.time() - start_time,
                        message=f"无法创建环境: {str(e)}",
                        details={}
                    )
                    self.results.append(result)
                    return result
            else:
                result = TestResult(
                    test_name="observation_space",
                    passed=False,
                    duration=time.time() - start_time,
                    message="Flybody 模块不可用",
                    details={}
                )
                self.results.append(result)
                return result
        
        env = self.env_cache[env_name]
        
        try:
            timestep = env.reset()
            observations = timestep.observation
            
            obs_info = {}
            total_size = 0
            
            self._log("观测空间详情:")
            for key, value in observations.items():
                if isinstance(value, np.ndarray):
                    size = value.size
                    total_size += size
                    obs_info[key] = {
                        "shape": list(value.shape),
                        "dtype": str(value.dtype),
                        "size": size,
                        "min": float(value.min()),
                        "max": float(value.max()),
                        "mean": float(value.mean()),
                    }
                    self._log(f"  {key}: shape={value.shape}, range=[{value.min():.4f}, {value.max():.4f}]")
            
            details = {
                "num_observations": len(observations),
                "total_observation_size": total_size,
                "observation_details": obs_info,
            }
            
            result = TestResult(
                test_name="observation_space",
                passed=True,
                duration=time.time() - start_time,
                message=f"观测空间测试完成, 共 {len(observations)} 个观测, 总大小 {total_size}",
                details=details
            )
            
        except Exception as e:
            result = TestResult(
                test_name="observation_space",
                passed=False,
                duration=time.time() - start_time,
                message=f"观测空间测试失败: {str(e)}",
                details={"error": str(e)}
            )
        
        self.results.append(result)
        self._log(f"结果: {'通过' if result.passed else '失败'} - {result.message}")
        return result
    
    # ============================================
    # 测试模块 6: 奖励系统测试
    # ============================================
    
    def test_reward_system(self, env_name: str = "template_task", num_steps: int = 100) -> TestResult:
        """测试奖励系统"""
        start_time = time.time()
        self._log("=" * 60)
        self._log("测试模块 6: 奖励系统测试")
        self._log("=" * 60)
        
        if env_name not in self.env_cache:
            if self.flybody_available:
                try:
                    self.env_cache[env_name] = self.fly_envs.template_task()
                except Exception as e:
                    result = TestResult(
                        test_name="reward_system",
                        passed=False,
                        duration=time.time() - start_time,
                        message=f"无法创建环境: {str(e)}",
                        details={}
                    )
                    self.results.append(result)
                    return result
            else:
                result = TestResult(
                    test_name="reward_system",
                    passed=False,
                    duration=time.time() - start_time,
                    message="Flybody 模块不可用",
                    details={}
                )
                self.results.append(result)
                return result
        
        env = self.env_cache[env_name]
        action_spec = env.action_spec()
        
        try:
            rewards = []
            discounts = []
            
            timestep = env.reset()
            
            for i in range(num_steps):
                action = np.random.uniform(
                    action_spec.minimum, 
                    action_spec.maximum
                )
                timestep = env.step(action)
                
                if timestep.reward is not None:
                    rewards.append(float(timestep.reward))
                if timestep.discount is not None:
                    discounts.append(float(timestep.discount))
                
                if timestep.last():
                    self._log(f"  Episode 在第 {i+1} 步终止")
                    break
            
            rewards = np.array(rewards)
            discounts = np.array(discounts)
            
            details = {
                "num_steps": len(rewards),
                "total_reward": float(np.sum(rewards)),
                "mean_reward": float(np.mean(rewards)),
                "std_reward": float(np.std(rewards)),
                "min_reward": float(np.min(rewards)),
                "max_reward": float(np.max(rewards)),
                "mean_discount": float(np.mean(discounts)) if len(discounts) > 0 else None,
            }
            
            self._log(f"  总步数: {details['num_steps']}")
            self._log(f"  总奖励: {details['total_reward']:.4f}")
            self._log(f"  平均奖励: {details['mean_reward']:.4f} ± {details['std_reward']:.4f}")
            self._log(f"  奖励范围: [{details['min_reward']:.4f}, {details['max_reward']:.4f}]")
            
            result = TestResult(
                test_name="reward_system",
                passed=True,
                duration=time.time() - start_time,
                message=f"奖励系统测试完成, 平均奖励: {details['mean_reward']:.4f}",
                details=details
            )
            
        except Exception as e:
            result = TestResult(
                test_name="reward_system",
                passed=False,
                duration=time.time() - start_time,
                message=f"奖励系统测试失败: {str(e)}",
                details={"error": str(e)}
            )
        
        self.results.append(result)
        self._log(f"结果: {'通过' if result.passed else '失败'} - {result.message}")
        return result
    
    # ============================================
    # 测试模块 7: 终止条件测试
    # ============================================
    
    def test_termination_conditions(self, env_name: str = "template_task", max_steps: int = 1000) -> TestResult:
        """测试终止条件"""
        start_time = time.time()
        self._log("=" * 60)
        self._log("测试模块 7: 终止条件测试")
        self._log("=" * 60)
        
        if env_name not in self.env_cache:
            if self.flybody_available:
                try:
                    self.env_cache[env_name] = self.fly_envs.template_task()
                except Exception as e:
                    result = TestResult(
                        test_name="termination_conditions",
                        passed=False,
                        duration=time.time() - start_time,
                        message=f"无法创建环境: {str(e)}",
                        details={}
                    )
                    self.results.append(result)
                    return result
            else:
                result = TestResult(
                    test_name="termination_conditions",
                    passed=False,
                    duration=time.time() - start_time,
                    message="Flybody 模块不可用",
                    details={}
                )
                self.results.append(result)
                return result
        
        env = self.env_cache[env_name]
        action_spec = env.action_spec()
        
        try:
            termination_reasons = []
            episode_lengths = []
            
            # 运行多个 episode
            for episode in range(5):
                timestep = env.reset()
                steps = 0
                
                for step in range(max_steps):
                    action = np.random.uniform(
                        action_spec.minimum, 
                        action_spec.maximum
                    )
                    timestep = env.step(action)
                    steps += 1
                    
                    if timestep.last():
                        # 检查终止原因
                        if timestep.discount == 0:
                            reason = "failure"
                        else:
                            reason = "time_limit"
                        termination_reasons.append(reason)
                        break
                else:
                    termination_reasons.append("max_steps_reached")
                
                episode_lengths.append(steps)
            
            details = {
                "num_episodes": 5,
                "episode_lengths": episode_lengths,
                "mean_episode_length": float(np.mean(episode_lengths)),
                "termination_reasons": termination_reasons,
                "termination_counts": {
                    "failure": termination_reasons.count("failure"),
                    "time_limit": termination_reasons.count("time_limit"),
                    "max_steps_reached": termination_reasons.count("max_steps_reached"),
                }
            }
            
            self._log(f"  平均 Episode 长度: {details['mean_episode_length']:.1f} 步")
            self._log(f"  终止原因统计: {details['termination_counts']}")
            
            result = TestResult(
                test_name="termination_conditions",
                passed=True,
                duration=time.time() - start_time,
                message="终止条件测试完成",
                details=details
            )
            
        except Exception as e:
            result = TestResult(
                test_name="termination_conditions",
                passed=False,
                duration=time.time() - start_time,
                message=f"终止条件测试失败: {str(e)}",
                details={"error": str(e)}
            )
        
        self.results.append(result)
        self._log(f"结果: {'通过' if result.passed else '失败'} - {result.message}")
        return result
    
    # ============================================
    # 测试模块 8: 性能基准测试
    # ============================================
    
    def test_performance_benchmark(self, env_name: str = "template_task", num_steps: int = 1000) -> TestResult:
        """性能基准测试"""
        start_time = time.time()
        self._log("=" * 60)
        self._log("测试模块 8: 性能基准测试")
        self._log("=" * 60)
        
        if env_name not in self.env_cache:
            if self.flybody_available:
                try:
                    self.env_cache[env_name] = self.fly_envs.template_task()
                except Exception as e:
                    result = TestResult(
                        test_name="performance_benchmark",
                        passed=False,
                        duration=time.time() - start_time,
                        message=f"无法创建环境: {str(e)}",
                        details={}
                    )
                    self.results.append(result)
                    return result
            else:
                result = TestResult(
                    test_name="performance_benchmark",
                    passed=False,
                    duration=time.time() - start_time,
                    message="Flybody 模块不可用",
                    details={}
                )
                self.results.append(result)
                return result
        
        env = self.env_cache[env_name]
        action_spec = env.action_spec()
        
        try:
            # 预热
            timestep = env.reset()
            for _ in range(10):
                action = np.random.uniform(action_spec.minimum, action_spec.maximum)
                timestep = env.step(action)
            
            # 正式测试
            step_times = []
            timestep = env.reset()
            
            for i in range(num_steps):
                step_start = time.perf_counter()
                action = np.random.uniform(action_spec.minimum, action_spec.maximum)
                timestep = env.step(action)
                step_times.append(time.perf_counter() - step_start)
                
                if timestep.last():
                    timestep = env.reset()
            
            step_times = np.array(step_times)
            
            details = {
                "num_steps": num_steps,
                "total_time": float(np.sum(step_times)),
                "mean_step_time_ms": float(np.mean(step_times) * 1000),
                "std_step_time_ms": float(np.std(step_times) * 1000),
                "min_step_time_ms": float(np.min(step_times) * 1000),
                "max_step_time_ms": float(np.max(step_times) * 1000),
                "steps_per_second": float(num_steps / np.sum(step_times)),
                "real_time_factor": float((num_steps * 0.002) / np.sum(step_times)),  # 假设控制时间步为2ms
            }
            
            self._log(f"  总步数: {num_steps}")
            self._log(f"  总时间: {details['total_time']:.2f} 秒")
            self._log(f"  平均步时间: {details['mean_step_time_ms']:.2f} ms")
            self._log(f"  每秒步数: {details['steps_per_second']:.1f}")
            self._log(f"  实时因子: {details['real_time_factor']:.1f}x")
            
            result = TestResult(
                test_name="performance_benchmark",
                passed=True,
                duration=time.time() - start_time,
                message=f"性能测试完成, {details['steps_per_second']:.1f} steps/s",
                details=details
            )
            
        except Exception as e:
            result = TestResult(
                test_name="performance_benchmark",
                passed=False,
                duration=time.time() - start_time,
                message=f"性能测试失败: {str(e)}",
                details={"error": str(e)}
            )
        
        self.results.append(result)
        self._log(f"结果: {'通过' if result.passed else '失败'} - {result.message}")
        return result
    
    # ============================================
    # 测试模块 9: 仿真演示
    # ============================================
    
    def run_simulation_demo(self, env_name: str = "template_task", num_steps: int = 500, 
                           policy: Optional[Callable] = None, save_video: bool = False) -> SimulationStats:
        """运行仿真演示"""
        self._log("=" * 60)
        self._log("测试模块 9: 仿真演示")
        self._log("=" * 60)
        
        if env_name not in self.env_cache:
            if self.flybody_available:
                self.env_cache[env_name] = self.fly_envs.template_task()
        
        env = self.env_cache[env_name]
        action_spec = env.action_spec()
        
        # 默认随机策略
        if policy is None:
            def random_policy(observation):
                return np.random.uniform(action_spec.minimum, action_spec.maximum)
            policy = random_policy
        
        frames = []
        total_reward = 0.0
        step_times = []
        termination_reason = "max_steps"
        
        timestep = env.reset()
        
        for i in range(num_steps):
            step_start = time.perf_counter()
            
            # 获取动作
            action = policy(timestep.observation)
            
            # 执行动作
            timestep = env.step(action)
            
            step_times.append(time.perf_counter() - step_start)
            
            if timestep.reward is not None:
                total_reward += timestep.reward
            
            # 渲染帧（如果需要）
            if save_video and self.dependencies.get('dm_control', False):
                try:
                    frame = env.physics.render(camera_id=0, height=480, width=640)
                    frames.append(frame)
                except Exception:
                    pass
            
            if timestep.last():
                if timestep.discount == 0:
                    termination_reason = "failure"
                else:
                    termination_reason = "time_limit"
                self._log(f"  Episode 在第 {i+1} 步终止, 原因: {termination_reason}")
                break
        
        stats = SimulationStats(
            total_steps=len(step_times),
            total_time=sum(step_times),
            avg_step_time=np.mean(step_times),
            total_reward=total_reward,
            avg_reward=total_reward / len(step_times) if step_times else 0,
            episode_length=len(step_times) * 0.002,  # 假设控制时间步为2ms
            termination_reason=termination_reason
        )
        
        self._log(f"  仿真统计:")
        self._log(f"    - 总步数: {stats.total_steps}")
        self._log(f"    - 总时间: {stats.total_time:.2f} 秒")
        self._log(f"    - 总奖励: {stats.total_reward:.4f}")
        self._log(f"    - 平均奖励: {stats.avg_reward:.4f}")
        self._log(f"    - Episode 长度: {stats.episode_length:.3f} 秒")
        
        # 保存视频
        if save_video and frames and self.dependencies.get('mediapy', False):
            try:
                import mediapy
                video_path = os.path.join(self.output_dir, f"{env_name}_demo.mp4")
                mediapy.write_video(video_path, frames, fps=30)
                self._log(f"  视频已保存: {video_path}")
            except Exception as e:
                self._log(f"  视频保存失败: {e}", "WARNING")
        
        return stats
    
    # ============================================
    # 测试模块 10: 常量与配置测试
    # ============================================
    
    def test_constants_and_config(self) -> TestResult:
        """测试常量与配置"""
        start_time = time.time()
        self._log("=" * 60)
        self._log("测试模块 10: 常量与配置测试")
        self._log("=" * 60)
        
        if not self.flybody_available:
            result = TestResult(
                test_name="constants_config",
                passed=False,
                duration=time.time() - start_time,
                message="Flybody 模块不可用",
                details={}
            )
            self.results.append(result)
            return result
        
        try:
            # 获取常量
            constants = {
                "WALK_CONTROL_TIMESTEP": self.task_constants._WALK_CONTROL_TIMESTEP,
                "WALK_PHYSICS_TIMESTEP": self.task_constants._WALK_PHYSICS_TIMESTEP,
                "FLY_CONTROL_TIMESTEP": self.task_constants._FLY_CONTROL_TIMESTEP,
                "FLY_PHYSICS_TIMESTEP": self.task_constants._FLY_PHYSICS_TIMESTEP,
                "TERMINAL_LINVEL": self.task_constants._TERMINAL_LINVEL,
                "TERMINAL_ANGVEL": self.task_constants._TERMINAL_ANGVEL,
                "BODY_PITCH_ANGLE": self.task_constants._BODY_PITCH_ANGLE,
                "WING_PARAMS": self.task_constants._WING_PARAMS,
            }
            
            self._log("任务常量:")
            for key, value in constants.items():
                if isinstance(value, dict):
                    self._log(f"  {key}:")
                    for k, v in value.items():
                        self._log(f"    - {k}: {v}")
                else:
                    self._log(f"  {key}: {value}")
            
            result = TestResult(
                test_name="constants_config",
                passed=True,
                duration=time.time() - start_time,
                message="常量与配置测试完成",
                details=constants
            )
            
        except Exception as e:
            result = TestResult(
                test_name="constants_config",
                passed=False,
                duration=time.time() - start_time,
                message=f"常量与配置测试失败: {str(e)}",
                details={"error": str(e)}
            )
        
        self.results.append(result)
        self._log(f"结果: {'通过' if result.passed else '失败'} - {result.message}")
        return result
    
    # ============================================
    # 综合测试运行器
    # ============================================
    
    def run_all_tests(self, skip_long_tests: bool = False) -> Dict[str, Any]:
        """运行所有测试"""
        self._log("\n" + "=" * 60)
        self._log("开始运行所有测试")
        self._log("=" * 60 + "\n")
        
        total_start = time.time()
        
        # 基础测试
        self.test_dependencies()
        self.test_fruitfly_model()
        self.test_task_environments()
        
        # 功能测试
        self.test_action_space()
        self.test_observation_space()
        
        if not skip_long_tests:
            self.test_reward_system(num_steps=100)
            self.test_termination_conditions(max_steps=500)
            self.test_performance_benchmark(num_steps=500)
        
        # 配置测试
        self.test_constants_and_config()
        
        # 仿真演示
        self.run_simulation_demo(num_steps=200)
        
        total_time = time.time() - total_start
        
        # 汇总结果
        passed = sum(1 for r in self.results if r.passed)
        failed = len(self.results) - passed
        
        summary = {
            "total_tests": len(self.results),
            "passed": passed,
            "failed": failed,
            "total_time": total_time,
            "pass_rate": passed / len(self.results) if self.results else 0,
            "results": [asdict(r) for r in self.results]
        }
        
        self._log("\n" + "=" * 60)
        self._log("测试汇总")
        self._log("=" * 60)
        self._log(f"总测试数: {summary['total_tests']}")
        self._log(f"通过: {summary['passed']}")
        self._log(f"失败: {summary['failed']}")
        self._log(f"通过率: {summary['pass_rate']*100:.1f}%")
        self._log(f"总耗时: {summary['total_time']:.2f} 秒")
        
        return summary
    
    def save_results(self, filename: str = "test_results.json"):
        """保存测试结果"""
        filepath = os.path.join(self.output_dir, filename)
        
        results_data = {
            "timestamp": datetime.now().isoformat(),
            "dependencies": self.dependencies,
            "results": [asdict(r) for r in self.results]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False, default=str)
        
        self._log(f"结果已保存: {filepath}")
        return filepath


# ============================================
# 命令行接口
# ============================================

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="Flybody 综合测试与仿真程序",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python flywire_exam.py                    # 运行所有测试
  python flywire_exam.py --quick            # 快速测试（跳过长时间测试）
  python flywire_exam.py --demo             # 仅运行仿真演示
  python flywire_exam.py --env walk_on_ball # 测试特定环境
  python flywire_exam.py --save-video       # 保存演示视频
        """
    )
    
    parser.add_argument('--quick', '-q', action='store_true',
                        help='快速测试模式，跳过长时间测试')
    parser.add_argument('--demo', action='store_true',
                        help='仅运行仿真演示')
    parser.add_argument('--env', type=str, default='template_task',
                        help='要测试的环境名称')
    parser.add_argument('--output', '-o', type=str, default='./flybody_results',
                        help='结果输出目录')
    parser.add_argument('--save-video', action='store_true',
                        help='保存仿真演示视频')
    parser.add_argument('--steps', type=int, default=500,
                        help='仿真步数')
    parser.add_argument('--verbose', '-v', action='store_true', default=True,
                        help='详细输出')
    
    args = parser.parse_args()
    
    # 创建测试实例
    exam = FlybodyExam(verbose=args.verbose, output_dir=args.output)
    
    if args.demo:
        # 仅运行演示
        exam.run_simulation_demo(
            env_name=args.env,
            num_steps=args.steps,
            save_video=args.save_video
        )
    else:
        # 运行所有测试
        summary = exam.run_all_tests(skip_long_tests=args.quick)
        
        # 保存结果
        exam.save_results()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
