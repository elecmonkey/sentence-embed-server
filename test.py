#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sentence Embedding API 测试脚本
测试API的可用性和性能
"""

import requests
import time
import json
import statistics
import concurrent.futures
from typing import List, Dict, Any
import sys

# API配置
BASE_URL = "http://127.0.0.1:5100"
HEADERS = {"Content-Type": "application/json"}

class APITester:
    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
    def test_api_availability(self) -> Dict[str, Any]:
        """测试API基本可用性"""
        print("=" * 50)
        print("🔍 测试API基本可用性")
        print("=" * 50)
        
        results = {}
        
        # 测试根路径
        try:
            print("📍 测试根路径 GET /")
            response = self.session.get(f"{self.base_url}/")
            if response.status_code == 200:
                data = response.json()
                print(f"✅ 根路径测试成功")
                print(f"   服务信息: {data.get('service')}")
                print(f"   模型: {data.get('model')}")
                print(f"   版本: {data.get('version')}")
                print(f"   嵌入维度: {data.get('embedding_dimension')}")
                results['root'] = {'status': 'success', 'data': data}
            else:
                print(f"❌ 根路径测试失败: {response.status_code}")
                results['root'] = {'status': 'failed', 'code': response.status_code}
        except Exception as e:
            print(f"❌ 根路径测试异常: {str(e)}")
            results['root'] = {'status': 'error', 'error': str(e)}
        
        # 测试健康检查
        try:
            print("\n🏥 测试健康检查 GET /health")
            response = self.session.get(f"{self.base_url}/health")
            if response.status_code == 200:
                data = response.json()
                print(f"✅ 健康检查成功")
                print(f"   状态: {data.get('status')}")
                print(f"   模型加载状态: {data.get('model_loaded')}")
                results['health'] = {'status': 'success', 'data': data}
            else:
                print(f"❌ 健康检查失败: {response.status_code}")
                results['health'] = {'status': 'failed', 'code': response.status_code}
        except Exception as e:
            print(f"❌ 健康检查异常: {str(e)}")
            results['health'] = {'status': 'error', 'error': str(e)}
        
        return results
    
    def test_embed_functionality(self) -> Dict[str, Any]:
        """测试嵌入向量生成功能"""
        print("\n" + "=" * 50)
        print("🧠 测试嵌入向量生成功能")
        print("=" * 50)
        
        results = {}
        
        # 测试正常情况
        test_cases = [
            {
                "name": "单个中文句子",
                "sentences": ["你好，世界！"]
            },
            {
                "name": "单个英文句子", 
                "sentences": ["Hello, world!"]
            },
            {
                "name": "多个句子",
                "sentences": [
                    "这是第一个句子。",
                    "This is the second sentence.",
                    "这是第三个句子，包含更多的内容和信息。"
                ]
            },
            {
                "name": "长句子",
                "sentences": ["这是一个非常长的句子，用来测试模型处理长文本的能力。它包含了很多词汇和复杂的语法结构，目的是验证API在处理复杂输入时的稳定性和准确性。"]
            }
        ]
        
        for i, test_case in enumerate(test_cases, 1):
            try:
                print(f"\n📝 测试用例 {i}: {test_case['name']}")
                payload = {"sentences": test_case["sentences"]}
                
                start_time = time.time()
                response = self.session.post(f"{self.base_url}/embed", json=payload)
                end_time = time.time()
                
                if response.status_code == 200:
                    data = response.json()
                    print(f"✅ 测试成功")
                    print(f"   响应时间: {(end_time - start_time):.3f}秒")
                    print(f"   句子数量: {data.get('count')}")
                    print(f"   向量维度: {data.get('dimension')}")
                    print(f"   嵌入向量数量: {len(data.get('embeddings', []))}")
                    
                    # 验证返回数据的正确性
                    embeddings = data.get('embeddings', [])
                    if len(embeddings) == len(test_case['sentences']):
                        print(f"   ✅ 向量数量正确")
                    else:
                        print(f"   ❌ 向量数量不匹配")
                    
                    if embeddings and len(embeddings[0]) == data.get('dimension'):
                        print(f"   ✅ 向量维度正确")
                    else:
                        print(f"   ❌ 向量维度不匹配")
                    
                    results[f'test_case_{i}'] = {
                        'status': 'success',
                        'response_time': end_time - start_time,
                        'data': data
                    }
                else:
                    print(f"❌ 测试失败: {response.status_code}")
                    print(f"   错误信息: {response.text}")
                    results[f'test_case_{i}'] = {
                        'status': 'failed',
                        'code': response.status_code,
                        'error': response.text
                    }
            except Exception as e:
                print(f"❌ 测试异常: {str(e)}")
                results[f'test_case_{i}'] = {'status': 'error', 'error': str(e)}
        
        # 测试边界情况
        print(f"\n🔍 测试边界情况")
        
        # 空句子列表
        try:
            print("📝 测试空句子列表")
            payload = {"sentences": []}
            response = self.session.post(f"{self.base_url}/embed", json=payload)
            if response.status_code == 400:
                print("✅ 正确处理空句子列表（返回400错误）")
                results['empty_sentences'] = {'status': 'success', 'expected_error': True}
            else:
                print(f"❌ 未正确处理空句子列表: {response.status_code}")
                results['empty_sentences'] = {'status': 'failed', 'code': response.status_code}
        except Exception as e:
            print(f"❌ 测试异常: {str(e)}")
            results['empty_sentences'] = {'status': 'error', 'error': str(e)}
        
        # 无效JSON
        try:
            print("📝 测试无效请求格式")
            response = self.session.post(f"{self.base_url}/embed", data="invalid json")
            if response.status_code in [400, 422]:
                print("✅ 正确处理无效请求格式")
                results['invalid_json'] = {'status': 'success', 'expected_error': True}
            else:
                print(f"❌ 未正确处理无效请求: {response.status_code}")
                results['invalid_json'] = {'status': 'failed', 'code': response.status_code}
        except Exception as e:
            print(f"❌ 测试异常: {str(e)}")
            results['invalid_json'] = {'status': 'error', 'error': str(e)}
        
        return results
    
    def test_performance(self) -> Dict[str, Any]:
        """性能测试"""
        print("\n" + "=" * 50)
        print("⚡ 性能测试")
        print("=" * 50)
        
        results = {}
        
        # 响应时间测试
        print("📊 响应时间测试")
        test_sentences = [
            "这是一个用于性能测试的句子。",
            "Performance testing sentence in English.",
            "性能测试中文句子，包含更多内容。"
        ]
        
        response_times = []
        for i in range(10):
            try:
                payload = {"sentences": test_sentences}
                start_time = time.time()
                response = self.session.post(f"{self.base_url}/embed", json=payload)
                end_time = time.time()
                
                if response.status_code == 200:
                    response_time = end_time - start_time
                    response_times.append(response_time)
                    print(f"   请求 {i+1}: {response_time:.3f}秒")
                else:
                    print(f"   请求 {i+1}: 失败 ({response.status_code})")
            except Exception as e:
                print(f"   请求 {i+1}: 异常 ({str(e)})")
        
        if response_times:
            avg_time = statistics.mean(response_times)
            min_time = min(response_times)
            max_time = max(response_times)
            median_time = statistics.median(response_times)
            
            print(f"\n📈 响应时间统计:")
            print(f"   平均响应时间: {avg_time:.3f}秒")
            print(f"   最快响应时间: {min_time:.3f}秒")
            print(f"   最慢响应时间: {max_time:.3f}秒")
            print(f"   中位数响应时间: {median_time:.3f}秒")
            
            results['response_time'] = {
                'average': avg_time,
                'min': min_time,
                'max': max_time,
                'median': median_time,
                'samples': len(response_times)
            }
        
        # 并发测试
        print(f"\n🚀 并发测试 (5个并发请求)")
        
        def make_request():
            try:
                payload = {"sentences": ["并发测试句子"]}
                start_time = time.time()
                response = self.session.post(f"{self.base_url}/embed", json=payload)
                end_time = time.time()
                return {
                    'success': response.status_code == 200,
                    'time': end_time - start_time,
                    'status_code': response.status_code
                }
            except Exception as e:
                return {
                    'success': False,
                    'error': str(e),
                    'time': None
                }
        
        concurrent_results = []
        start_time = time.time()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request) for _ in range(5)]
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                result = future.result()
                concurrent_results.append(result)
                if result['success']:
                    print(f"   并发请求 {i}: 成功 ({result['time']:.3f}秒)")
                else:
                    print(f"   并发请求 {i}: 失败")
        
        total_time = time.time() - start_time
        successful_requests = sum(1 for r in concurrent_results if r['success'])
        
        print(f"\n📊 并发测试结果:")
        print(f"   总耗时: {total_time:.3f}秒")
        print(f"   成功请求: {successful_requests}/5")
        print(f"   成功率: {(successful_requests/5)*100:.1f}%")
        
        results['concurrent'] = {
            'total_time': total_time,
            'successful_requests': successful_requests,
            'total_requests': 5,
            'success_rate': (successful_requests/5)*100
        }
        
        # 大批量测试
        print(f"\n📦 大批量句子测试")
        large_sentences = [f"这是第{i}个测试句子，用于测试大批量处理能力。" for i in range(50)]
        
        try:
            payload = {"sentences": large_sentences}
            start_time = time.time()
            response = self.session.post(f"{self.base_url}/embed", json=payload)
            end_time = time.time()
            
            if response.status_code == 200:
                data = response.json()
                processing_time = end_time - start_time
                sentences_per_second = len(large_sentences) / processing_time
                
                print(f"✅ 大批量测试成功")
                print(f"   处理句子数: {len(large_sentences)}")
                print(f"   总耗时: {processing_time:.3f}秒")
                print(f"   处理速度: {sentences_per_second:.1f} 句子/秒")
                
                results['batch_processing'] = {
                    'sentences_count': len(large_sentences),
                    'processing_time': processing_time,
                    'sentences_per_second': sentences_per_second,
                    'success': True
                }
            else:
                print(f"❌ 大批量测试失败: {response.status_code}")
                results['batch_processing'] = {
                    'success': False,
                    'status_code': response.status_code
                }
        except Exception as e:
            print(f"❌ 大批量测试异常: {str(e)}")
            results['batch_processing'] = {
                'success': False,
                'error': str(e)
            }
        
        return results
    
    def test_semantic_similarity(self) -> Dict[str, Any]:
        """语义相似性测试"""
        print("\n" + "=" * 50)
        print("🧠 语义相似性测试")
        print("=" * 50)
        
        results = {}
        
        # 定义测试用例：相似句子对和不相似句子对
        similar_pairs = [
            {
                "name": "中文同义句",
                "sentences": ["今天天气很好", "今日天气不错"],
                "expected_similarity": "high"
            },
            {
                "name": "英文同义句",
                "sentences": ["Hello world", "Hi there world"],
                "expected_similarity": "high"
            },
            {
                "name": "中英翻译对",
                "sentences": ["你好世界", "Hello world"],
                "expected_similarity": "high"
            },
            {
                "name": "相似表达",
                "sentences": ["我喜欢编程", "我热爱写代码"],
                "expected_similarity": "medium"
            }
        ]
        
        dissimilar_pairs = [
            {
                "name": "完全不同主题",
                "sentences": ["今天天气很好", "我喜欢吃苹果"],
                "expected_similarity": "low"
            },
            {
                "name": "中英不同内容",
                "sentences": ["天气预报", "Computer programming"],
                "expected_similarity": "low"
            }
        ]
        
        def cosine_similarity(vec1, vec2):
            """计算余弦相似度"""
            import math
            dot_product = sum(a * b for a, b in zip(vec1, vec2))
            magnitude1 = math.sqrt(sum(a * a for a in vec1))
            magnitude2 = math.sqrt(sum(b * b for b in vec2))
            if magnitude1 == 0 or magnitude2 == 0:
                return 0
            return dot_product / (magnitude1 * magnitude2)
        
        def evaluate_similarity(similarity_score, expected):
            """评估相似度是否符合预期"""
            if expected == "high":
                return similarity_score > 0.7
            elif expected == "medium":
                return 0.3 < similarity_score <= 0.7
            elif expected == "low":
                return similarity_score <= 0.3
            return False
        
        print("📊 测试相似句子对:")
        similar_results = []
        
        for i, pair in enumerate(similar_pairs, 1):
            try:
                print(f"\n📝 测试 {i}: {pair['name']}")
                print(f"   句子1: {pair['sentences'][0]}")
                print(f"   句子2: {pair['sentences'][1]}")
                
                payload = {"sentences": pair["sentences"]}
                response = self.session.post(f"{self.base_url}/embed", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    embeddings = data["embeddings"]
                    
                    # 计算余弦相似度
                    similarity = cosine_similarity(embeddings[0], embeddings[1])
                    is_correct = evaluate_similarity(similarity, pair["expected_similarity"])
                    
                    status = "✅" if is_correct else "⚠️"
                    print(f"   {status} 相似度: {similarity:.4f} (期望: {pair['expected_similarity']})")
                    
                    similar_results.append({
                        'name': pair['name'],
                        'similarity': similarity,
                        'expected': pair['expected_similarity'],
                        'correct': is_correct,
                        'status': 'success'
                    })
                else:
                    print(f"   ❌ 请求失败: {response.status_code}")
                    similar_results.append({
                        'name': pair['name'],
                        'status': 'failed',
                        'error': response.status_code
                    })
            except Exception as e:
                print(f"   ❌ 测试异常: {str(e)}")
                similar_results.append({
                    'name': pair['name'],
                    'status': 'error',
                    'error': str(e)
                })
        
        print(f"\n📊 测试不相似句子对:")
        dissimilar_results = []
        
        for i, pair in enumerate(dissimilar_pairs, 1):
            try:
                print(f"\n📝 测试 {i}: {pair['name']}")
                print(f"   句子1: {pair['sentences'][0]}")
                print(f"   句子2: {pair['sentences'][1]}")
                
                payload = {"sentences": pair["sentences"]}
                response = self.session.post(f"{self.base_url}/embed", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    embeddings = data["embeddings"]
                    
                    # 计算余弦相似度
                    similarity = cosine_similarity(embeddings[0], embeddings[1])
                    is_correct = evaluate_similarity(similarity, pair["expected_similarity"])
                    
                    status = "✅" if is_correct else "⚠️"
                    print(f"   {status} 相似度: {similarity:.4f} (期望: {pair['expected_similarity']})")
                    
                    dissimilar_results.append({
                        'name': pair['name'],
                        'similarity': similarity,
                        'expected': pair['expected_similarity'],
                        'correct': is_correct,
                        'status': 'success'
                    })
                else:
                    print(f"   ❌ 请求失败: {response.status_code}")
                    dissimilar_results.append({
                        'name': pair['name'],
                        'status': 'failed',
                        'error': response.status_code
                    })
            except Exception as e:
                print(f"   ❌ 测试异常: {str(e)}")
                dissimilar_results.append({
                    'name': pair['name'],
                    'status': 'error',
                    'error': str(e)
                })
        
        # 语义聚类测试
        print(f"\n🔍 语义聚类测试:")
        cluster_sentences = [
            "今天天气很好",
            "今日阳光明媚", 
            "我喜欢编程",
            "我热爱写代码",
            "苹果很好吃",
            "水果味道不错"
        ]
        
        cluster_results = {}
        try:
            print("📝 测试句子聚类能力")
            payload = {"sentences": cluster_sentences}
            response = self.session.post(f"{self.base_url}/embed", json=payload)
            
            if response.status_code == 200:
                data = response.json()
                embeddings = data["embeddings"]
                
                # 计算所有句子对的相似度
                similarities = []
                for i in range(len(embeddings)):
                    for j in range(i + 1, len(embeddings)):
                        sim = cosine_similarity(embeddings[i], embeddings[j])
                        similarities.append({
                            'sentence1': cluster_sentences[i],
                            'sentence2': cluster_sentences[j],
                            'similarity': sim
                        })
                
                # 按相似度排序
                similarities.sort(key=lambda x: x['similarity'], reverse=True)
                
                print("   📊 句子相似度排名 (前5名):")
                for i, sim in enumerate(similarities[:5], 1):
                    print(f"   {i}. {sim['similarity']:.4f} - \"{sim['sentence1']}\" vs \"{sim['sentence2']}\"")
                
                cluster_results = {
                    'status': 'success',
                    'similarities': similarities[:10],  # 保存前10个结果
                    'total_pairs': len(similarities)
                }
            else:
                print(f"   ❌ 聚类测试失败: {response.status_code}")
                cluster_results = {'status': 'failed', 'error': response.status_code}
        except Exception as e:
            print(f"   ❌ 聚类测试异常: {str(e)}")
            cluster_results = {'status': 'error', 'error': str(e)}
        
        # 统计结果
        similar_correct = sum(1 for r in similar_results if r.get('correct', False))
        dissimilar_correct = sum(1 for r in dissimilar_results if r.get('correct', False))
        total_correct = similar_correct + dissimilar_correct
        total_tests = len(similar_results) + len(dissimilar_results)
        
        print(f"\n📈 语义测试统计:")
        print(f"   相似句子对正确率: {similar_correct}/{len(similar_results)}")
        print(f"   不相似句子对正确率: {dissimilar_correct}/{len(dissimilar_results)}")
        print(f"   总体正确率: {total_correct}/{total_tests} ({(total_correct/total_tests)*100:.1f}%)")
        
        results = {
            'similar_pairs': similar_results,
            'dissimilar_pairs': dissimilar_results,
            'clustering': cluster_results,
            'statistics': {
                'similar_correct': similar_correct,
                'dissimilar_correct': dissimilar_correct,
                'total_correct': total_correct,
                'total_tests': total_tests,
                'accuracy': (total_correct/total_tests)*100 if total_tests > 0 else 0
            }
        }
        
        return results
    
    def run_all_tests(self) -> Dict[str, Any]:
        """运行所有测试"""
        print("🚀 开始API测试")
        print(f"目标URL: {self.base_url}")
        
        all_results = {}
        
        # 检查API是否可访问
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=5)
            if response.status_code != 200:
                print(f"❌ API不可访问，状态码: {response.status_code}")
                print("请确保API服务正在运行在 http://127.0.0.1:5100")
                return {'error': 'API不可访问'}
        except Exception as e:
            print(f"❌ 无法连接到API: {str(e)}")
            print("请确保API服务正在运行在 http://127.0.0.1:5100")
            return {'error': f'连接失败: {str(e)}'}
        
        # 运行测试
        all_results['availability'] = self.test_api_availability()
        all_results['functionality'] = self.test_embed_functionality()
        all_results['performance'] = self.test_performance()
        all_results['semantic'] = self.test_semantic_similarity()
        
        return all_results
    
    def generate_report(self, results: Dict[str, Any]) -> None:
        """生成测试报告"""
        print("\n" + "=" * 60)
        print("📋 测试报告总结")
        print("=" * 60)
        
        if 'error' in results:
            print(f"❌ 测试失败: {results['error']}")
            return
        
        # 可用性测试总结
        availability = results.get('availability', {})
        print(f"\n🔍 API可用性测试:")
        for test_name, result in availability.items():
            status = "✅" if result.get('status') == 'success' else "❌"
            print(f"   {status} {test_name}")
        
        # 功能测试总结
        functionality = results.get('functionality', {})
        print(f"\n🧠 功能测试:")
        success_count = sum(1 for r in functionality.values() if r.get('status') == 'success')
        total_count = len(functionality)
        print(f"   成功: {success_count}/{total_count}")
        
        # 性能测试总结
        performance = results.get('performance', {})
        print(f"\n⚡ 性能测试:")
        
        if 'response_time' in performance:
            rt = performance['response_time']
            print(f"   平均响应时间: {rt['average']:.3f}秒")
        
        if 'concurrent' in performance:
            ct = performance['concurrent']
            print(f"   并发成功率: {ct['success_rate']:.1f}%")
        
        if 'batch_processing' in performance:
            bp = performance['batch_processing']
            if bp.get('success'):
                print(f"   批量处理速度: {bp['sentences_per_second']:.1f} 句子/秒")
        
        # 语义测试总结
        semantic = results.get('semantic', {})
        print(f"\n🎯 语义测试:")
        
        if 'statistics' in semantic:
            stats = semantic['statistics']
            accuracy = stats.get('accuracy', 0)
            total_correct = stats.get('total_correct', 0)
            total_tests = stats.get('total_tests', 0)
            print(f"   总体准确率: {accuracy:.1f}% ({total_correct}/{total_tests})")
            print(f"   相似句子对: {stats.get('similar_correct', 0)}/{len(semantic.get('similar_pairs', []))}")
            print(f"   不相似句子对: {stats.get('dissimilar_correct', 0)}/{len(semantic.get('dissimilar_pairs', []))}")
        else:
            print(f"   语义测试数据不可用")
        
        print(f"\n✅ 测试完成！")


def main():
    """主函数"""
    if len(sys.argv) > 1:
        base_url = sys.argv[1]
    else:
        base_url = BASE_URL
    
    tester = APITester(base_url)
    results = tester.run_all_tests()
    tester.generate_report(results)
    
    # 保存详细结果到文件
    with open('test_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n📄 详细测试结果已保存到 test_results.json")


if __name__ == "__main__":
    main()